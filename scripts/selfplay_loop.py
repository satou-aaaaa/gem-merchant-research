"""自己対戦で葉の評価の重みを学ぶループ（R-004）。

1世代 = ①チャンピオンの重みで自分同士の対局（fmcts）→ ②全局面の「特徴の差」と勝ち負けで
ロジスティック回帰 → ③学んだ重み（挑戦者）とチャンピオンを先後入れ替えで対戦 →
④勝率が --accept（0.55）以上なら挑戦者を新しいチャンピオンにする。

    python scripts/selfplay_loop.py --generations 1 --games 400 --pairs 100 --workers 4
    # → models/eval_champion.npy（チャンピオンの重み）・models/loop_log.jsonl（世代ごとの記録）
    #   最初のチャンピオンは手作りの評価（fast_mcts.HAND_WEIGHTS）

重い回し方（Actions）: research-run.yml の command に
`python scripts/selfplay_loop.py --generations 5 --out $RESEARCH_OUT` を渡す。
学ぶ重みは序盤・終盤の2組（fast_mcts.diff_features）。評価は sigmoid(差/4) なので、
回帰の係数を4倍したものが重みになる。対局の乱数はすべて種から決まるので、同じ引数なら同じ結果になる。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gem_merchant import fast
from gem_merchant import fast_mcts as fm
from gem_merchant.arena import wilson
from gem_merchant.game import new_game


def _outcome(s, i: int) -> float:
    r = fast.result(s)
    return 0.5 if r < 0 else float(r == i)


def play(
    w0: np.ndarray,
    w1: np.ndarray,
    iters: int,
    seed: int,
    record: bool,
    nfeat: int = 0,
    values: bool = False,
):
    """w0（先手）と w1（後手）で1局。record なら毎手番の（特徴の差, 手番の人）も返す。
    記録する特徴の数は nfeat（0 なら fm.N_FEAT）。values なら、毎手番の探索の根の値
    （手番の人から見た、選んだ手の平均の値。手が1つだけの手番は -1）も4つ目に返す（R-016）。"""
    nf = nfeat or fm.N_FEAT
    s = fast.from_state(new_game(seed))
    ws = (w0, w1)
    xs, who, vs = [], [], []
    k = 0
    while not s[fast.DONE]:
        i = int(s[fast.TURN]) % 2
        if record:
            x = np.empty(2 * nf)
            fm.diff_features(s, i, x)
            xs.append(x)
            who.append(i)
        a, _, v = fm.search(s, iters, 0.7, 6, (seed * 1000003 + k) % (2**31), ws[i])
        if record:
            vs.append(v)
        fast.apply(s, a)
        k += 1
    winner = int(fast.result(s))
    pts = (int(s[fast.PL[0] + fast.P_PTS]), int(s[fast.PL[1] + fast.P_PTS]))
    capped = winner < 0 or max(pts) < 15
    if not record:
        return winner, pts, capped
    y = [_outcome(s, i) for i in who]
    if values:
        return np.array(xs), np.array(y), capped, np.array(vs)
    return np.array(xs), np.array(y), capped


def _selfplay_job(args):
    w, iters, seed, nfeat = args
    return play(w, w, iters, seed, True, nfeat, values=True)


def mix_target(y: np.ndarray, v: np.ndarray, mix: float) -> np.ndarray:
    """学びの目標（R-016）: mix×終局の勝ち負け ＋ (1−mix)×探索の根の値。mix=1 なら勝ち負けだけ。
    根の値の無い手番（手が1つだけ、v<0）は勝ち負けだけを使う。"""
    t = mix * y + (1.0 - mix) * v
    return np.where(v < 0, y, t)


def group_val_loss(x, y, t, groups, seed: int, val_frac: float = 0.1) -> float:
    """対局ごとに1割を検証に取り分け、残りを目標 t で学んだ式の、検証の局面での
    「終局の勝ち負け」に対する損失（R-015 と同じ分け方）。"""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    val_ids = rng.choice(ids, max(1, int(len(ids) * val_frac)), replace=False)
    vi = np.isin(groups, val_ids)
    b = fit(x[~vi], t[~vi])
    return log_loss(x[vi], y[vi], b)


def _gate_job(args):
    wa, wb, iters, seed = args
    out = []
    for a_first in (True, False):
        winner, pts, _ = (
            play(wa, wb, iters, seed, False) if a_first else play(wb, wa, iters, seed, False)
        )
        ia = 0 if a_first else 1
        out.append((0.5 if winner < 0 else float(winner == ia), pts[ia] - pts[1 - ia]))
    return out


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 30) -> np.ndarray:
    """切片なしのロジスティック回帰（ニュートン法、L2 つき）。特徴の差は符号を変えると勝ち負けも
    入れ替わる（対称）ので、切片は入れない。返すのは係数（長さ 2*N_FEAT）。"""
    b = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(x @ b)))
        g = x.T @ (p - y) + l2 * b
        h = (x * (p * (1 - p))[:, None]).T @ x + l2 * np.eye(x.shape[1])
        step = np.linalg.solve(h, g)
        b -= step
        if np.abs(step).max() < 1e-8:
            break
    return b


def log_loss(x: np.ndarray, y: np.ndarray, b: np.ndarray) -> float:
    p = np.clip(1.0 / (1.0 + np.exp(-(x @ b))), 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def _mlp_logits(xs: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, base=0.0):
    a = xs @ w1.T
    t1 = np.tanh(a + b1)
    t2 = np.tanh(b1 - a)
    return base + (t1 - t2) @ w2, t1, t2


def fit_mlp(
    x: np.ndarray,
    y: np.ndarray,
    hidden: int,
    seed: int = 0,
    l2: float = 1e-4,
    epochs: int = 80,
    batch: int = 512,
    lr: float = 3e-3,
    val_frac: float = 0.1,
    groups: np.ndarray | None = None,
    linear: bool = True,
    val_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """隠れ層1つ（tanh）の評価を学ぶ（R-015）。差は g(x) − g(−x) の形で、手番の入れ替えに対称。
    linear なら先に直線の式（fit）を学びの局面で学んで固定し、隠れ層はその残りだけを学ぶ。
    局面の1割を検証に取り分け（groups があれば対局ごとに分ける。同じ対局の局面は似ているので）、検証の損失が一番小さかった回の重みを返す（Adam、ミニバッチ）。
    val_mask（真偽の配列）を渡すと、その局面を検証に使う（学ぶ局面の数を変えて同じ検証で比べる、R-018）。
    返すのは fast_mcts.evaluate_w に渡せる (hidden+1, 2n+1) の配列と、損失の記録。"""
    m = x.shape[1]
    if hidden > m + 1:
        raise ValueError(f"隠れ層は入力の数+1（{m + 1}）まで")
    rng = np.random.default_rng(seed)
    if val_mask is not None:
        vi, ti = np.flatnonzero(val_mask), np.flatnonzero(~val_mask)
    elif groups is None:
        perm = rng.permutation(len(y))
        nv = int(len(y) * val_frac)
        vi, ti = np.sort(perm[:nv]), np.sort(perm[nv:])
    else:
        ids = np.unique(groups)
        val_ids = rng.choice(ids, max(1, int(len(ids) * val_frac)), replace=False)
        in_val = np.isin(groups, val_ids)
        vi, ti = np.flatnonzero(in_val), np.flatnonzero(~in_val)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    xs = x / scale
    lin = fit(x[ti], y[ti]) if linear else np.zeros(m)
    base = x @ lin
    bt, bv = base[ti], base[vi]
    xt, yt, xv, yv = xs[ti], y[ti], xs[vi], y[vi]
    params = [
        rng.normal(0, 1 / np.sqrt(m), (hidden, m)),
        rng.uniform(-1, 1, hidden),
        rng.normal(0, 0.01 if linear else 0.1, hidden),
    ]
    mom = [np.zeros_like(p) for p in params]
    vel = [np.zeros_like(p) for p in params]

    def loss(xx, yy, ps, bb):
        z, _, _ = _mlp_logits(xx, *ps, bb)
        p = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9)
        return float(-(yy * np.log(p) + (1 - yy) * np.log(1 - p)).mean())

    best = (loss(xv, yv, params, bv), [p.copy() for p in params], 0)
    step = 0
    for ep in range(epochs):
        order = rng.permutation(len(yt))
        for k in range(0, len(order), batch):
            idx = order[k : k + batch]
            xb, yb = xt[idx], yt[idx]
            w1, b1, w2 = params
            z, t1, t2 = _mlp_logits(xb, w1, b1, w2, bt[idx])
            g = (1 / (1 + np.exp(-z)) - yb) / len(yb)
            gw2 = (t1 - t2).T @ g
            da = g[:, None] * w2 * (2 - t1**2 - t2**2)
            db = (g[:, None] * w2 * (t2**2 - t1**2)).sum(axis=0)
            grads = [da.T @ xb + l2 * w1, db, gw2 + l2 * w2]
            step += 1
            for j, (p, gr) in enumerate(zip(params, grads, strict=True)):
                mom[j] = 0.9 * mom[j] + 0.1 * gr
                vel[j] = 0.999 * vel[j] + 0.001 * gr**2
                mh = mom[j] / (1 - 0.9**step)
                vh = vel[j] / (1 - 0.999**step)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)
        v = loss(xv, yv, params, bv)
        if v < best[0]:
            best = (v, [p.copy() for p in params], ep + 1)
    w1, b1, w2 = best[1]
    out = np.zeros((hidden + 2, m + 1))
    out[:hidden, :m] = w1 / scale
    out[:hidden, m] = b1
    out[hidden, :hidden] = 4.0 * w2  # evaluate_w は sigmoid(差/4)
    out[hidden + 1, :m] = 4.0 * lin
    info = {
        "val_loss": round(best[0], 4),
        "train_loss": round(loss(xt, yt, best[1], bt), 4),
        "best_epoch": best[2],
        "val_index": vi,
    }
    return out, info


def mlp_log_loss(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """fit_mlp の重み（evaluate_w の形）での損失。"""
    hid = w.shape[0] - 2
    m = w.shape[1] - 1
    z, _, _ = _mlp_logits(x, w[:hid, :m], w[:hid, m], w[hid, :hid] / 4.0, x @ w[hid + 1, :m] / 4.0)
    p = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def gate(ex, wa, wb, iters: int, pairs: int, seed: int) -> dict:
    parts = list(ex.map(_gate_job, [(wa, wb, iters, seed + k) for k in range(pairs)]))
    flat = [r for p in parts for r in p]
    wins = sum(r[0] for r in flat)
    n = len(flat)
    lo, hi = wilson(wins, n)
    return {
        "games": n,
        "rate": wins / n,
        "ci": [lo, hi],
        "diff": sum(r[1] for r in flat) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=1)
    ap.add_argument("--games", type=int, default=400, help="1世代の自分同士の局数")
    ap.add_argument("--iters", type=int, default=1000, help="自分同士の対局の探索回数")
    ap.add_argument("--pairs", type=int, default=100, help="入れ替え戦の組（2倍の局数）")
    ap.add_argument("--gate-iters", type=int, default=2000)
    ap.add_argument("--accept", type=float, default=0.55)
    ap.add_argument("--window", type=int, default=2, help="学習に使う直近の世代数")
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument(
        "--features",
        type=int,
        default=fm.N_FEAT,
        choices=(fm.N_FEAT, fm.N_FEAT_X),
        help="挑戦者が使う特徴の数（R-012 で足した特徴は fm.N_FEAT_X）",
    )
    ap.add_argument(
        "--hidden",
        type=int,
        default=0,
        help="0 なら直線の式。正なら隠れ層1つ（その数のユニット）の評価を学ぶ（R-015）",
    )
    ap.add_argument(
        "--no-linear", action="store_true", help="隠れ層だけで学ぶ（直線の項を入れない）"
    )
    ap.add_argument("--l2", type=float, default=1e-4, help="隠れ層つきの評価の L2")
    ap.add_argument(
        "--value-mix",
        type=float,
        default=1.0,
        help="学びの目標の勝ち負けの割合（残りは探索の根の値、R-016）。1 なら勝ち負けだけ",
    )
    ap.add_argument(
        "--compare-mix",
        type=float,
        nargs="*",
        default=[],
        help="比べるためだけに、この割合でも学んで同じ関門を通す（採否には使わない、R-016）",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "models"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    champ_path = out / "eval_champion.npy"
    log_path = out / "loop_log.jsonl"
    champ = np.load(champ_path) if champ_path.exists() else fm.HAND_WEIGHTS.copy()
    gen0 = sum(1 for _ in log_path.open()) if log_path.exists() else 0
    data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    with ProcessPoolExecutor(max(1, args.workers)) as ex:
        for g in range(gen0, gen0 + args.generations):
            t = time.time()
            seed = args.seed + g * 10000
            nf = args.features
            jobs = [(champ, args.iters, seed + k, nf) for k in range(args.games)]
            games = list(ex.map(_selfplay_job, jobs, chunksize=2))
            capped = sum(c for _, _, c, _ in games)
            data.append(
                (
                    np.concatenate([x for x, _, _, _ in games]),
                    np.concatenate([y for _, y, _, _ in games]),
                    np.concatenate(
                        [np.full(len(y), seed + k) for k, (_, y, _, _) in enumerate(games)]
                    ),
                    np.concatenate([v for _, _, _, v in games]),
                )
            )
            data = data[-args.window :]
            x = np.concatenate([d[0] for d in data])
            y = np.concatenate([d[1] for d in data])
            grp = np.concatenate([d[2] for d in data])
            v = np.concatenate([d[3] for d in data])
            b = fit(x, mix_target(y, v, args.value_mix))
            cand = (4.0 * b).reshape(2, nf)
            if champ.shape[0] > 2:  # 隠れ層つきのチャンピオン（R-015）
                loss_champ = mlp_log_loss(x, y, champ)
            else:
                champ_wide = np.zeros((2, nf))  # 足した特徴の重みは0（チャンピオンと同じ値）
                champ_wide[:, : champ.shape[1]] = champ
                loss_champ = log_loss(x, y, champ_wide.reshape(-1) / 4.0)
            loss_cand = log_loss(x, y, b)
            loss_base = None  # 同じ局面で今の8特徴だけを学び直したときの損失（比べるため）
            if nf > fm.N_FEAT:
                cols = np.r_[0 : fm.N_FEAT, nf : nf + fm.N_FEAT]
                loss_base = round(log_loss(x[:, cols], y, fit(x[:, cols], y)), 4)
            mlp = None
            if args.hidden > 0:
                # 直線の式（同じ特徴）と同じ検証の局面で比べる
                cand, info = fit_mlp(
                    x, y, args.hidden, seed=seed, l2=args.l2, groups=grp, linear=not args.no_linear
                )
                vi = info.pop("val_index")
                tr = np.ones(len(y), bool)
                tr[vi] = False
                b_tr = fit(x[tr], y[tr])
                info["val_loss_linear"] = round(log_loss(x[vi], y[vi], b_tr), 4)
                info["hidden"] = args.hidden
                info["linear"] = not args.no_linear
                info["l2"] = args.l2
                mlp = info
                loss_cand = mlp_log_loss(x, y, cand)
                np.save(out / f"candidate_g{g:03d}.npy", cand)
            r = gate(ex, cand, champ, args.gate_iters, args.pairs, seed + 5000)
            compare = None
            if args.compare_mix or args.value_mix != 1.0:
                has_v = v >= 0
                compare = {
                    "value_corr": round(float(np.corrcoef(v[has_v], y[has_v])[0, 1]), 4),
                    "mixes": [],
                }
                for mx in [args.value_mix, *args.compare_mix]:
                    t_mx = mix_target(y, v, mx)
                    b_mx = fit(x, t_mx)
                    row = {
                        "mix": mx,
                        "val_loss": round(group_val_loss(x, y, t_mx, grp, seed), 4),
                        "loss": round(log_loss(x, y, b_mx), 4),
                    }
                    if mx == args.value_mix:
                        row["gate"] = "main"
                    else:
                        c_mx = (4.0 * b_mx).reshape(2, nf)
                        rc = gate(ex, c_mx, champ, args.gate_iters, args.pairs, seed + 5000)
                        row["candidate"] = np.round(c_mx, 4).tolist()
                        row["gate"] = {
                            k: (np.round(q, 4).tolist() if k == "ci" else round(q, 4))
                            for k, q in rc.items()
                        }
                        print(f"  比べ mix={mx}: 勝率 {rc['rate']:.3f} {rc['ci']}", flush=True)
                    compare["mixes"].append(row)
            accepted = r["rate"] >= args.accept
            if accepted:
                champ = cand
                np.save(champ_path, champ)
            rec = {
                "generation": g,
                "selfplay_games": args.games,
                "selfplay_iters": args.iters,
                "features": nf,
                "capped_games": capped,
                "positions": len(y),
                "loss_champion": round(loss_champ, 4),
                "loss_candidate": round(loss_cand, 4),
                "loss_base_refit": loss_base,
                "mlp": mlp,
                "value_mix": args.value_mix,
                "compare": compare,
                "candidate": np.round(cand, 4).tolist()
                if mlp is None
                else f"candidate_g{g:03d}.npy",
                "gate_iters": args.gate_iters,
                "gate": {
                    k: (np.round(v, 4).tolist() if k == "ci" else round(v, 4)) for k, v in r.items()
                },
                "accepted": accepted,
                "seconds": round(time.time() - t),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            lo, hi = r["ci"]
            print(
                f"世代{g}: 局面{len(y)} 損失 {loss_champ:.4f}→{loss_cand:.4f} "
                f"挑戦者の勝率 {r['rate']:.3f} [{lo:.3f}, {hi:.3f}] 点差 {r['diff']:+.2f} "
                f"{'採用' if accepted else '不採用'}（{rec['seconds']}秒）",
                flush=True,
            )
    if not champ_path.exists():
        np.save(champ_path, champ)


if __name__ == "__main__":
    main()
