"""検証の損失と関門の勝率がずれる理由を、手の並べ方の一致で調べる（R-022）。

R-018 と同じ作り方の局面（今のチャンピオンの自分同士、fmcts1000）で、手番ごとに
先生の探索（チャンピオンの評価の fmcts2000、--deep を付ければ fmcts10000 も）が選んだ手を記録する。
続けて、評価の式ごとに根の手（fast_mcts.reduced、探索と同じ手の集まり）を1手先の評価で並べ、
先生の手を1番に置けた割合・上位3手に入れた割合・先生の手の順位の平均を測る。
また式ごとに、その式の評価で同じ探索（fmcts2000）を回したときの手が先生の手と同じだった割合も測る。
1手先の局面は、手番の人に見えない札を --dets 通りに混ぜ直した平均で評価する（本当の山札を覗かない）。
あわせて、各局面の「終局の勝ち負け」に対する損失（R-018 の検証の損失と同じ量）も出す。

    python scripts/r022_move_agreement.py --games 200 --workers 4 --deep 10000 --out models/r022
    # → models/r022/summary.json

式: チャンピオン（models/eval_champion.npy）・R-018 の直線と隠れ層（models/r018/）・手作りの評価。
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

from gem_merchant import fast
from gem_merchant import fast_mcts as fm
from gem_merchant.arena import wilson
from gem_merchant.game import new_game

# 関門（fmcts2000、先後入れ替え200局）でチャンピオンに対する勝率。手作りは R-004 の 0.750 の裏返し。
GATE = {"champion": 0.5, "linear": 0.45, "mlp": 0.38, "hand": 0.25}


def load_evals(champion: str, r018: str) -> dict[str, np.ndarray]:
    return {
        "champion": np.load(champion),
        "linear": np.load(Path(r018) / "candidate_linear.npy"),
        "mlp": np.load(Path(r018) / "candidate_mlp.npy"),
        "hand": fm.HAND_WEIGHTS.copy(),
    }


@njit(cache=True)
def _determinize_seeded(s, me, seed):
    """numba の乱数は numba の中で種を決めないと効かないので、種を決めてから混ぜ直す。"""
    np.random.seed(seed)
    fm.determinize(s, me)


def rank_moves(s, acts: np.ndarray, w: np.ndarray, dets: int, seed: int) -> np.ndarray:
    """根の手それぞれの1手先の評価（手番の人から見た値、見えない札を dets 通り混ぜ直した平均）。"""
    me = int(s[fast.TURN]) % 2
    vals = np.zeros(len(acts))
    for d in range(dets):
        base = s.copy()
        _determinize_seeded(base, me, (seed * 7919 + d) % (2**31))
        for j, a in enumerate(acts):
            t = base.copy()
            fast.apply(t, a)
            vals[j] += fm.evaluate_w(t, me, w)
    return vals / dets


def _same(a, b) -> bool:
    return bool(np.array_equal(a, b))


def game_job(args):
    evals, iters, teach, deep, dets, seed = args
    champ = evals["champion"]
    s = fast.from_state(new_game(seed))
    buf = np.empty((fast.MAX_ACTIONS, fast.A_SIZE), dtype=np.int32)
    acts = np.empty((fast.MAX_ACTIONS, fast.A_SIZE), dtype=np.int32)
    rows = []
    who = []
    k = 0
    while not s[fast.DONE]:
        i = int(s[fast.TURN]) % 2
        nr = fm.reduced(s, buf, acts)
        ks = (seed * 1000003 + k) % (2**31)
        if nr > 1:
            root = acts[:nr].copy()
            teachers = {}
            for name, it in (("t2000", teach), ("t_deep", deep)):
                if it <= 0:
                    continue
                a, _, _ = fm.search(s, it, 0.7, 6, (ks + 17) % (2**31), champ)
                teachers[name] = next(j for j in range(nr) if _same(root[j], a))
            x = np.empty(2 * fm.N_FEAT_X)
            fm.diff_features(s, i, x)
            row = {"n": nr, "teach": teachers, "x": x, "ranks": {}, "own": {}}
            # 式ごとに自分の評価で fmcts{teach} を回したときの手（チャンピオンは t2000 そのもの）
            for name, w in evals.items():
                if name == "champion":
                    row["own"][name] = teachers.get("t2000", -1)
                    continue
                a, _, _ = fm.search(s, teach, 0.7, 6, (ks + 17) % (2**31), w)
                row["own"][name] = next(j for j in range(nr) if _same(root[j], a))
            for name, w in evals.items():
                v = rank_moves(s, root, w, dets, ks)
                order = np.argsort(-v, kind="stable")
                pos = np.empty(nr, dtype=np.int64)
                pos[order] = np.arange(nr)
                row["ranks"][name] = {t: int(pos[j]) for t, j in teachers.items()}
            rows.append(row)
            who.append(i)
        a, _, _ = fm.search(s, iters, 0.7, 6, ks, champ)
        fast.apply(s, a)
        k += 1
    r = int(fast.result(s))
    for row, i in zip(rows, who, strict=True):
        row["y"] = 0.5 if r < 0 else float(r == i)
    return rows


def diff_of(x: np.ndarray, w: np.ndarray) -> float:
    """evaluate_w と同じ「差」（sigmoid(差/4)）。x は 14特徴の diff_features。"""
    nx = fm.N_FEAT_X
    if w.shape[0] > 2:
        return float(fm.mlp_diff(x[: w.shape[1] - 1], w))
    n = w.shape[1]
    xx = np.concatenate([x[:n], x[nx : nx + n]])
    return float(w[0] @ xx[:n] + w[1] @ xx[n:])


def summarize(rows: list[dict], evals: dict, teacher: str) -> dict:
    out = {}
    use = [r for r in rows if teacher in r["teach"]]
    n = len(use)
    for name, w in evals.items():
        pos = np.array([r["ranks"][name][teacher] for r in use])
        top1, top3 = int((pos == 0).sum()), int((pos < 3).sum())
        rel = np.array([(p) / max(1, r["n"] - 1) for p, r in zip(pos, use, strict=True)])
        p = np.array([1 / (1 + np.exp(-diff_of(r["x"], w) / 4)) for r in use])
        p = np.clip(p, 1e-9, 1 - 1e-9)
        y = np.array([r["y"] for r in use])
        own = sum(r["own"][name] == r["teach"][teacher] for r in use)
        out[name] = {
            "positions": n,
            "own_search_agree": round(own / n, 4),
            "own_search_agree_ci": [round(v, 4) for v in wilson(own, n)],
            "top1": round(top1 / n, 4),
            "top1_ci": [round(v, 4) for v in wilson(top1, n)],
            "top3": round(top3 / n, 4),
            "top3_ci": [round(v, 4) for v in wilson(top3, n)],
            "mean_rank": round(float(pos.mean()) + 1, 3),
            "mean_rel_rank": round(float(rel.mean()), 4),
            "loss": round(float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), 4),
            "gate": GATE[name],
        }
    return out


def paired(rows: list[dict], a: str, b: str, teacher: str) -> dict:
    """同じ局面での1番一致の差（a − b）と、局面ごとの差の95%区間（正規近似）。"""
    use = [r for r in rows if teacher in r["teach"]]
    d = np.array(
        [(r["ranks"][a][teacher] == 0) - (r["ranks"][b][teacher] == 0) for r in use], float
    )
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {
        "diff": round(d.mean(), 4),
        "ci": [round(d.mean() - 1.96 * se, 4), round(d.mean() + 1.96 * se, 4)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--iters", type=int, default=1000, help="局面を作る自分同士の探索回数")
    ap.add_argument("--teach", type=int, default=2000, help="先生の探索回数")
    ap.add_argument("--deep", type=int, default=0, help="もう1人の深い先生の探索回数（0 なら無し）")
    ap.add_argument("--dets", type=int, default=4, help="1手先を評価するときの札の混ぜ直しの数")
    ap.add_argument("--seed", type=int, default=410000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--champion", default=str(ROOT / "models/eval_champion.npy"))
    ap.add_argument("--r018", default=str(ROOT / "models/r018"))
    ap.add_argument("--out", default=str(ROOT / "models/r022"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    evals = load_evals(args.champion, args.r018)
    t0 = time.time()
    jobs = [
        (evals, args.iters, args.teach, args.deep, args.dets, args.seed + g)
        for g in range(args.games)
    ]
    with ProcessPoolExecutor(max(1, args.workers)) as ex:
        rows = [r for g in ex.map(game_job, jobs, chunksize=2) for r in g]
    secs = time.time() - t0
    summary = {
        "games": args.games,
        "seed": args.seed,
        "iters": args.iters,
        "dets": args.dets,
        "positions": len(rows),
        "mean_moves": round(float(np.mean([r["n"] for r in rows])), 2),
        "seconds": round(secs),
        "teacher_2000": summarize(rows, evals, "t2000"),
        "paired_2000": {
            f"{a}-{b}": paired(rows, a, b, "t2000")
            for a, b in (("champion", "linear"), ("champion", "mlp"), ("linear", "mlp"))
        },
    }
    if args.deep > 0:
        summary["teacher_deep_iters"] = args.deep
        summary["teacher_deep"] = summarize(rows, evals, "t_deep")
        summary["paired_deep"] = {
            f"{a}-{b}": paired(rows, a, b, "t_deep")
            for a, b in (("champion", "linear"), ("champion", "mlp"), ("linear", "mlp"))
        }
        agree = [r["teach"]["t2000"] == r["teach"]["t_deep"] for r in rows]
        summary["teachers_agree"] = round(float(np.mean(agree)), 4)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
