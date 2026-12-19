"""学ぶ局面を10倍に増やして、直線と隠れ層つきの評価を比べ直す（R-018）。

今のチャンピオン（models/eval_champion.npy）の自分同士の対局（fmcts1000）を --games 局指し、
全局面の14特徴の差を記録する。対局ごとに1割を検証に取り分け（R-015 と同じ分け方）、
残りで「直線（14特徴）」と「直線＋隠れ層」（selfplay_loop.fit_mlp）を学び、検証の損失を比べる。
学びに使う対局の数を --sizes で変えたときの検証の損失も記録する（同じ検証の局面で）。
最後に、全部の局面で学んだ2つの挑戦者を、同じ関門（fmcts2000、先後入れ替え --pairs 組）で
チャンピオンと比べる。

    python scripts/r018_scale.py --games 4000 --workers 4 --out models/r018
    # → models/r018/summary.json・candidate_linear.npy・candidate_mlp.npy

重い回し方（Actions）: research-run.yml の command に `python scripts/r018_scale.py --out $RESEARCH_OUT`。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gem_merchant import fast_mcts as fm

_spec = importlib.util.spec_from_file_location("selfplay_loop", ROOT / "scripts/selfplay_loop.py")
sl = importlib.util.module_from_spec(_spec)
sys.modules["selfplay_loop"] = sl
_spec.loader.exec_module(sl)


def _round_gate(r: dict) -> dict:
    return {k: (np.round(v, 4).tolist() if k == "ci" else round(v, 4)) for k, v in r.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--sizes", type=int, nargs="*", default=[400, 1000, 2000])
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--gate-iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=400000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--champion", default=str(ROOT / "models/eval_champion.npy"))
    ap.add_argument("--out", default=str(ROOT / "models/r018"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    champ = np.load(args.champion)
    nf = fm.N_FEAT_X
    t0 = time.time()
    with ProcessPoolExecutor(max(1, args.workers)) as ex:
        jobs = [(champ, args.iters, args.seed + k, nf) for k in range(args.games)]
        games = list(ex.map(sl._selfplay_job, jobs, chunksize=4))
        t_play = time.time() - t0
        print(f"自分同士 {args.games} 局（{t_play:.0f}秒）", flush=True)
        x = np.concatenate([g[0] for g in games])
        y = np.concatenate([g[1] for g in games])
        grp = np.concatenate([np.full(len(g[1]), k) for k, g in enumerate(games)])
        capped = int(sum(g[2] for g in games))

        # 全部の対局で、対局ごとに1割を検証に分ける（fit_mlp と同じ乱数で同じ分け方）
        mlp_w, info = sl.fit_mlp(x, y, args.hidden, seed=args.seed, groups=grp)
        vi = info.pop("val_index")
        val = np.zeros(len(y), bool)
        val[vi] = True
        val_games = np.unique(grp[val])
        train_games = np.setdiff1d(np.arange(args.games), val_games)
        b_lin = sl.fit(x[~val], y[~val])
        rows = []
        champ_wide = np.zeros((2, nf))
        champ_wide[:, : champ.shape[1]] = champ
        loss_champ_val = sl.log_loss(x[val], y[val], champ_wide.reshape(-1) / 4.0)
        # 学びに使う対局を減らしたとき（検証の局面は同じ）
        for n in [*args.sizes, len(train_games)]:
            use = np.isin(grp, train_games[:n])
            bl = sl.fit(x[use], y[use])
            row = {
                "train_games": int(n),
                "train_positions": int(use.sum()),
                "val_loss_linear": round(sl.log_loss(x[val], y[val], bl), 4),
            }
            if n < len(train_games):
                sub = use | val
                _, inf_s = sl.fit_mlp(
                    x[sub], y[sub], args.hidden, seed=args.seed, val_mask=val[sub]
                )
                row["val_loss_mlp"] = inf_s["val_loss"]
                row["best_epoch"] = inf_s["best_epoch"]
            else:
                row["val_loss_mlp"] = info["val_loss"]
                row["best_epoch"] = info["best_epoch"]
            rows.append(row)
            print(
                f"  学び{n}局: 直線 {row['val_loss_linear']} 隠れ層 {row['val_loss_mlp']}",
                flush=True,
            )

        # 関門は全部の局面で学んだ式（直線は全局面で学び直す。隠れ層は検証で止めた重み）
        b_all = sl.fit(x, y)
        cand_lin = (4.0 * b_all).reshape(2, nf)
        np.save(out / "candidate_linear.npy", cand_lin)
        np.save(out / "candidate_mlp.npy", mlp_w)
        t1 = time.time()
        g_lin = sl.gate(ex, cand_lin, champ, args.gate_iters, args.pairs, args.seed + 50000)
        print(f"関門 直線: {g_lin['rate']:.3f} {g_lin['ci']}", flush=True)
        g_mlp = sl.gate(ex, mlp_w, champ, args.gate_iters, args.pairs, args.seed + 50000)
        print(f"関門 隠れ層: {g_mlp['rate']:.3f} {g_mlp['ci']}", flush=True)
        t_gate = time.time() - t1

    summary = {
        "games": args.games,
        "iters": args.iters,
        "seed": args.seed,
        "positions": len(y),
        "capped_games": capped,
        "val_games": len(val_games),
        "val_positions": int(val.sum()),
        "val_loss_champion": round(loss_champ_val, 4),
        "val_loss_linear_trainsplit": round(sl.log_loss(x[val], y[val], b_lin), 4),
        "scale": rows,
        "hidden": args.hidden,
        "gate_iters": args.gate_iters,
        "gate_linear": _round_gate(g_lin),
        "gate_mlp": _round_gate(g_mlp),
        "seconds_selfplay": round(t_play),
        "seconds_gate": round(t_gate),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
