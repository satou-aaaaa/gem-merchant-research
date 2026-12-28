"""深い探索の手を1番に置くことを目標に評価を学ぶ（R-023）。

R-022 と同じ作り方の局面（今のチャンピオンの自分同士、fmcts1000）で、手が2つ以上ある手番ごとに
先生（チャンピオンの評価の fmcts10000）が選んだ手と、根の手（fast_mcts.reduced）それぞれの
1手先の特徴（14特徴の diff_features、見えない札を --dets 通り混ぜ直した平均）を記録する。

学び方（手の比べ合い: Tesauro 1989、探索の手との一致: Hoki・Kaneko 2014）:
  根の手どうしのソフトマックス P(j) ∝ exp(F_j·b) で、先生の手の対数損失（L2 つき）を最小にする
  （条件つきロジット。凸なのでニュートン法）。式の向きは手の比べ合いで決まるが、大きさは
  決まらない（探索の中の sigmoid(差/4) には大きさが効く）ので、学びの局面の「終局の勝ち負け」に
  対する対数損失が最小になる倍率 c を1つだけ合わせる（向きは変えない）。

学びと検証は対局ごとに分ける（--val-games 局を検証に）。検証の局面で、先生の手を1番に置けた割合を
チャンピオン・R-018 の直線・同じ局面を勝ち負けで学び直した直線（8・14特徴）・手の比べ合いで
学んだ直線（8・14特徴）について出し、比べ合いの2つは関門（fmcts2000、先後入れ替え --pairs×2 局）で
チャンピオンと戦わせる。1番の判定は、どの式も混ぜ直しの平均の特徴に式をかけた「差」で並べる。

    python scripts/r023_rank_learning.py --games 400 --val-games 80 --workers 4 --out models/r023
    # → models/r023/summary.json・candidate_rank8.npy・candidate_rank14.npy
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from selfplay_loop import fit, gate, log_loss

from gem_merchant import fast
from gem_merchant import fast_mcts as fm
from gem_merchant.arena import wilson
from gem_merchant.game import new_game

NX = fm.N_FEAT_X
N8 = fm.N_FEAT
COLS8 = np.r_[0:N8, NX : NX + N8]  # 14特徴の diff_features から8特徴の分を取る列


@njit(cache=True)
def _determinize_seeded(s, me, seed):
    np.random.seed(seed)
    fm.determinize(s, me)


def successor_features(s, acts: np.ndarray, dets: int, seed: int) -> np.ndarray:
    """根の手それぞれの1手先の 14特徴の diff_features（手番の人から見る、混ぜ直し dets 通りの平均）。
    終局になる手は、勝ちなら大きな点の差・負けなら逆にする代わりに、そのままの特徴を使う（まれ）。"""
    me = int(s[fast.TURN]) % 2
    out = np.zeros((len(acts), 2 * NX))
    x = np.empty(2 * NX)
    for d in range(dets):
        base = s.copy()
        _determinize_seeded(base, me, (seed * 7919 + d) % (2**31))
        for j, a in enumerate(acts):
            t = base.copy()
            fast.apply(t, a)
            fm.diff_features(t, me, x)
            out[j] += x
    return out / dets


def game_job(args):
    champ, iters, teach, dets, seed = args
    s = fast.from_state(new_game(seed))
    buf = np.empty((fast.MAX_ACTIONS, fast.A_SIZE), dtype=np.int32)
    acts = np.empty((fast.MAX_ACTIONS, fast.A_SIZE), dtype=np.int32)
    rows = []
    k = 0
    while not s[fast.DONE]:
        i = int(s[fast.TURN]) % 2
        nr = fm.reduced(s, buf, acts)
        ks = (seed * 1000003 + k) % (2**31)
        if nr > 1:
            root = acts[:nr].copy()
            a, _, _ = fm.search(s, teach, 0.7, 6, (ks + 17) % (2**31), champ)
            t = next(j for j in range(nr) if np.array_equal(root[j], a))
            x = np.empty(2 * NX)
            fm.diff_features(s, i, x)
            rows.append({"F": successor_features(s, root, dets, ks), "t": t, "x": x, "who": i})
        a, _, _ = fm.search(s, iters, 0.7, 6, ks, champ)
        fast.apply(s, a)
        k += 1
    r = int(fast.result(s))
    for row in rows:
        row["y"] = 0.5 if r < 0 else float(r == row.pop("who"))
        row["game"] = seed
    return rows


def fit_rank(rows: list[dict], cols: np.ndarray, l2: float = 1.0, steps: int = 50) -> np.ndarray:
    """根の手どうしのソフトマックスで先生の手の対数損失を最小にする b（ニュートン法、L2 つき）。"""
    m = len(cols)
    b = np.zeros(m)
    fs = [r["F"][:, cols] for r in rows]
    ts = [r["t"] for r in rows]
    for _ in range(steps):
        g = l2 * b
        h = l2 * np.eye(m)
        for f, t in zip(fs, ts, strict=True):
            z = f @ b
            p = np.exp(z - z.max())
            p /= p.sum()
            mu = p @ f
            g += mu - f[t]
            fc = f - mu
            h += (fc * p[:, None]).T @ fc
        step = np.linalg.solve(h, g)
        b -= step
        if np.abs(step).max() < 1e-8:
            break
    return b


def rank_loss(rows: list[dict], cols: np.ndarray, b: np.ndarray) -> float:
    tot = 0.0
    for r in rows:
        z = r["F"][:, cols] @ b
        z = z - z.max()
        tot -= z[r["t"]] - np.log(np.exp(z).sum())
    return tot / len(rows)


def calibrate(x: np.ndarray, y: np.ndarray, b: np.ndarray) -> float:
    """sigmoid(c·x·b) の勝ち負けに対する対数損失が最小の倍率 c（1次元のニュートン法）。"""
    z = x @ b
    c = 1.0 / max(1e-9, np.std(z))
    for _ in range(50):
        p = 1 / (1 + np.exp(-c * z))
        g = ((p - y) * z).sum()
        h = (p * (1 - p) * z * z).sum() + 1e-12
        c -= g / h
        if abs(g / h) < 1e-10:
            break
    return float(c)


def to_w(b: np.ndarray, n: int) -> np.ndarray:
    """selfplay_loop と同じ形（sigmoid(差/4)）の重み (2, n)。b は sigmoid(x·b) の係数。"""
    return (4.0 * b).reshape(2, n)


def flat_of(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """重み (2, n) を、14特徴の diff_features の列と sigmoid(x·b) の係数 b にする。"""
    n = w.shape[1]
    cols = COLS8 if n == N8 else np.arange(2 * NX)
    return cols, w.reshape(-1) / 4.0


def agreement(rows: list[dict], cols: np.ndarray, b: np.ndarray) -> dict:
    top1 = top3 = 0
    for r in rows:
        v = r["F"][:, cols] @ b
        order = np.argsort(-v, kind="stable")
        pos = int(np.where(order == r["t"])[0][0])
        top1 += pos == 0
        top3 += pos < 3
    n = len(rows)
    x = np.array([r["x"][cols] for r in rows])
    y = np.array([r["y"] for r in rows])
    return {
        "top1": round(top1 / n, 4),
        "top1_ci": [round(v, 4) for v in wilson(top1, n)],
        "top3": round(top3 / n, 4),
        "loss": round(log_loss(x, y, b), 4),
        "rank_loss": round(rank_loss(rows, cols, b), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--val-games", type=int, default=80)
    ap.add_argument("--iters", type=int, default=1000, help="局面を作る自分同士の探索回数")
    ap.add_argument("--teach", type=int, default=10000, help="先生の探索回数")
    ap.add_argument("--dets", type=int, default=4)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--pairs", type=int, default=100, help="関門の組（先後入れ替えで2局ずつ）")
    ap.add_argument("--gate-iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=423000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--champion", default=str(ROOT / "models/eval_champion.npy"))
    ap.add_argument("--r018", default=str(ROOT / "models/r018"))
    ap.add_argument("--out", default=str(ROOT / "models/r023"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    champ = np.load(args.champion)
    t0 = time.time()
    jobs = [(champ, args.iters, args.teach, args.dets, args.seed + g) for g in range(args.games)]
    with ProcessPoolExecutor(max(1, args.workers)) as ex:
        rows = [r for g in ex.map(game_job, jobs, chunksize=1) for r in g]
        t_data = time.time() - t0
        val_ids = set(range(args.seed + args.games - args.val_games, args.seed + args.games))
        tr = [r for r in rows if r["game"] not in val_ids]
        va = [r for r in rows if r["game"] in val_ids]
        xtr = np.array([r["x"] for r in tr])
        ytr = np.array([r["y"] for r in tr])

        models: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "champion": flat_of(champ),
            "r018_linear": flat_of(np.load(Path(args.r018) / "candidate_linear.npy")),
        }
        cands = {}
        for n, cols in ((8, COLS8), (14, np.arange(2 * NX))):
            models[f"outcome{n}"] = (cols, fit(xtr[:, cols], ytr))
            br = fit_rank(tr, cols, args.l2)
            c = calibrate(xtr[:, cols], ytr, br)
            models[f"rank{n}"] = (cols, c * br)
            cands[f"rank{n}"] = {"w": to_w(c * br, n), "scale": round(c, 4)}
        res = {name: agreement(va, cols, b) for name, (cols, b) in models.items()}
        for name, info in cands.items():
            np.save(out / f"candidate_{name}.npy", info["w"])
            g = gate(ex, info["w"], champ, args.gate_iters, args.pairs, args.seed + 90000)
            res[name]["gate"] = {
                "games": g["games"],
                "rate": round(g["rate"], 4),
                "ci": [round(v, 4) for v in g["ci"]],
                "diff": round(g["diff"], 3),
            }
            res[name]["scale"] = info["scale"]
    summary = {
        "games": args.games,
        "val_games": args.val_games,
        "seed": args.seed,
        "iters": args.iters,
        "teach": args.teach,
        "dets": args.dets,
        "l2": args.l2,
        "train_positions": len(tr),
        "val_positions": len(va),
        "mean_moves": round(float(np.mean([len(r["F"]) for r in rows])), 2),
        "seconds_data": round(t_data),
        "seconds": round(time.time() - t0),
        "gate_iters": args.gate_iters,
        "models": res,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
