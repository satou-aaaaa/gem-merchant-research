"""チャンピオンより深い探索の値を目標に学ぶ（R-020）。

R-016 では、学ぶ評価と同じ深さ（fmcts1000）の根の値をまぜても強くならなかった。目標が
チャンピオン自身の見立てに寄るため。ここでは先生を学ぶ側より強くする（TreeStrap・AlphaZero の
「探索の値は学ぶ網より強い探索から取る」）: 自分同士の局面を fmcts10000 で探索し直した根の値を目標にする。

2つの段に分ける。

1. label（重い、Actions の shards で並べる）: 今のチャンピオンの自分同士の対局（fmcts1000）を
   --games 局指し、毎手番の局面を fmcts10000（--deep-iters）で探索し直して根の値を取る。
   特徴の差 x・終局の勝ち負け y・指した探索の根の値 v・深い探索の根の値 vd・対局の番号を npz に書く。

       python scripts/r020_deep_target.py label --games 100 --seed-base 500000 --shard 0 --out $RESEARCH_OUT

2. train（軽い）: label の npz を全部読み、目標を「勝ち負けだけ」「深い値だけ」「半々」にした
   直線の挑戦者（14特徴、R-016 と同じ fit）を作り、対局ごとに分けた検証の損失を測り、
   同じ関門（fmcts2000、先後入れ替え --pairs 組）でチャンピオンと比べる。

       python scripts/r020_deep_target.py train --data runs/ --out models/r020

3. confirm（採否の確かめ）: 関門を通りそうな挑戦者を、別の種でもっと多くの局数（既定 800局）で確かめる。

       python scripts/r020_deep_target.py confirm --candidate models/r020/candidate_deep.npy --out models/r020/confirm.json

長い label は1局ごとに $RESEARCH_YIELD_FILE を見て、あれば書き終えて終わる（research-run が枠を譲るとき）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gem_merchant import fast
from gem_merchant import fast_mcts as fm
from gem_merchant.game import new_game

_spec = importlib.util.spec_from_file_location("selfplay_loop", ROOT / "scripts/selfplay_loop.py")
sl = importlib.util.module_from_spec(_spec)
sys.modules["selfplay_loop"] = sl
_spec.loader.exec_module(sl)

TARGETS = {"outcome": 1.0, "deep": 0.0, "half": 0.5}


def label_game(args):
    """1局指して、毎手番の（特徴の差, 勝ち負けの手番, 指した探索の値, 深い探索の値）を返す。"""
    w, iters, deep_iters, seed = args
    nf = fm.N_FEAT_X
    s = fast.from_state(new_game(seed))
    xs, who, vs, vds = [], [], [], []
    k = 0
    while not s[fast.DONE]:
        i = int(s[fast.TURN]) % 2
        x = np.empty(2 * nf)
        fm.diff_features(s, i, x)
        rs = (seed * 1000003 + k) % (2**31)
        _, _, vd = fm.search(s.copy(), deep_iters, 0.7, 6, (rs + 7919) % (2**31), w)
        a, _, v = fm.search(s, iters, 0.7, 6, rs, w)
        xs.append(x)
        who.append(i)
        vs.append(v)
        vds.append(vd)
        fast.apply(s, a)
        k += 1
    y = [sl._outcome(s, i) for i in who]
    return np.array(xs), np.array(y), np.array(vs), np.array(vds)


def _yield_requested() -> bool:
    f = os.environ.get("RESEARCH_YIELD_FILE")
    return bool(f) and Path(f).exists()


def cmd_label(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shard = args.shard
    if shard is None:  # research-run の shards: 名前の後ろの -<番号>
        tail = str(out).rsplit("-", 1)[-1]
        shard = int(tail) if tail.isdigit() else 0
    champ = np.load(args.champion)
    seed0 = args.seed_base + shard * args.games
    t0 = time.time()
    parts = []
    stopped = False
    with ProcessPoolExecutor(max(1, args.workers)) as ex:
        jobs = [(champ, args.iters, args.deep_iters, seed0 + k) for k in range(args.games)]
        for k, g in enumerate(ex.map(label_game, jobs)):
            parts.append((seed0 + k, g))
            print(f"  {k + 1}/{args.games} 局（{time.time() - t0:.0f}秒）", flush=True)
            if _yield_requested():
                stopped = True
                print("枠を譲るので、ここまでを書いて終わる", flush=True)
                ex.shutdown(wait=False, cancel_futures=True)
                break
    x = np.concatenate([g[0] for _, g in parts])
    y = np.concatenate([g[1] for _, g in parts])
    v = np.concatenate([g[2] for _, g in parts])
    vd = np.concatenate([g[3] for _, g in parts])
    grp = np.concatenate([np.full(len(g[1]), sd) for sd, g in parts])
    np.savez_compressed(out / f"label_{shard:02d}.npz", x=x, y=y, v=v, vd=vd, grp=grp)
    info = {
        "shard": shard,
        "games": len(parts),
        "positions": len(y),
        "seed_first": seed0,
        "iters": args.iters,
        "deep_iters": args.deep_iters,
        "yielded": stopped,
        "seconds": round(time.time() - t0),
    }
    (out / f"label_{shard:02d}.json").write_text(json.dumps(info, ensure_ascii=False) + "\n")
    print(json.dumps(info, ensure_ascii=False))


def load_labels(data: Path):
    files = sorted(data.rglob("label_*.npz"))
    if not files:
        raise SystemExit(f"{data} に label_*.npz が無い")
    zs = [np.load(f) for f in files]
    return {k: np.concatenate([z[k] for z in zs]) for k in ("x", "y", "v", "vd", "grp")}, len(files)


def cmd_train(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d, nfiles = load_labels(Path(args.data))
    x, y, v, vd, grp = d["x"], d["y"], d["v"], d["vd"], d["grp"]
    champ = np.load(args.champion)
    nf = fm.N_FEAT_X
    champ_wide = np.zeros((2, nf))
    champ_wide[:, : champ.shape[1]] = champ
    has = vd >= 0

    # 目標の当たり具合: 深い値・浅い値が終局の勝ち負けをどれだけ言い当てるか（手が1つだけの手番は除く）
    def bce(p, t):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).mean())

    summary = {
        "label_files": nfiles,
        "games": len(np.unique(grp)),
        "positions": len(y),
        "positions_with_value": int(has.sum()),
        "loss_vs_outcome": {
            "shallow_value": round(bce(v[has], y[has]), 4),
            "deep_value": round(bce(vd[has], y[has]), 4),
        },
        "mean_abs_deep_minus_shallow": round(float(np.abs(vd[has] - v[has]).mean()), 4),
        "candidates": {},
    }
    # チャンピオンの検証の損失（学ばずにそのまま、同じ検証の局面で）
    rng = np.random.default_rng(args.seed)
    ids = np.unique(grp)
    val_ids = rng.choice(ids, max(1, int(len(ids) * 0.1)), replace=False)
    vi = np.isin(grp, val_ids)
    summary["val_loss_champion"] = round(sl.log_loss(x[vi], y[vi], champ_wide.reshape(-1) / 4.0), 4)
    t0 = time.time()
    with ProcessPoolExecutor(max(1, args.workers)) as ex:
        for name, mix in TARGETS.items():
            t = sl.mix_target(y, vd, mix)
            b = sl.fit(x, t)
            w = (4.0 * b).reshape(2, nf)
            np.save(out / f"candidate_{name}.npy", w)
            g = sl.gate(ex, w, champ, args.gate_iters, args.pairs, args.seed + 50000)
            row = {
                "mix_outcome": mix,
                "val_loss": round(sl.group_val_loss(x, y, t, grp, args.seed), 4),
                "weight_norm": round(float(np.linalg.norm(w)), 3),
                "gate": {
                    k: (np.round(val, 4).tolist() if k == "ci" else round(val, 4))
                    for k, val in g.items()
                },
            }
            summary["candidates"][name] = row
            print(f"{name}: 損失 {row['val_loss']} 関門 {row['gate']}", flush=True)
    summary["gate_iters"] = args.gate_iters
    summary["pairs"] = args.pairs
    summary["seconds_gate"] = round(time.time() - t0)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


def cmd_confirm(args) -> None:
    """学んだ挑戦者を、関門と別の種でもう一度チャンピオンと戦わせる（採否の確かめ）。"""
    w = np.load(args.candidate)
    champ = np.load(args.champion)
    t0 = time.time()
    with ProcessPoolExecutor(max(1, args.workers)) as ex:
        g = sl.gate(ex, w, champ, args.gate_iters, args.pairs, args.seed)
    row = {
        "candidate": args.candidate,
        "gate_iters": args.gate_iters,
        "pairs": args.pairs,
        "seed": args.seed,
        **{k: (np.round(v, 4).tolist() if k == "ci" else round(v, 4)) for k, v in g.items()},
        "seconds": round(time.time() - t0),
    }
    if args.out:
        Path(args.out).write_text(json.dumps(row, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(row, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("label")
    la.add_argument("--games", type=int, default=100)
    la.add_argument("--iters", type=int, default=1000)
    la.add_argument("--deep-iters", type=int, default=10000)
    la.add_argument("--seed-base", type=int, default=500000)
    la.add_argument("--shard", type=int, default=None)
    la.add_argument("--workers", type=int, default=4)
    la.add_argument("--champion", default=str(ROOT / "models/eval_champion.npy"))
    la.add_argument("--out", default=str(ROOT / "models/r020"))
    tr = sub.add_parser("train")
    tr.add_argument("--data", required=True)
    tr.add_argument("--pairs", type=int, default=100)
    tr.add_argument("--gate-iters", type=int, default=2000)
    tr.add_argument("--seed", type=int, default=500000)
    tr.add_argument("--workers", type=int, default=4)
    tr.add_argument("--champion", default=str(ROOT / "models/eval_champion.npy"))
    tr.add_argument("--out", default=str(ROOT / "models/r020"))
    co = sub.add_parser("confirm")
    co.add_argument("--candidate", required=True)
    co.add_argument("--pairs", type=int, default=400)
    co.add_argument("--gate-iters", type=int, default=2000)
    co.add_argument("--seed", type=int, default=700000)
    co.add_argument("--workers", type=int, default=4)
    co.add_argument("--champion", default=str(ROOT / "models/eval_champion.npy"))
    co.add_argument("--out", default=None)
    args = ap.parse_args()
    {"label": cmd_label, "train": cmd_train, "confirm": cmd_confirm}[args.cmd](args)


if __name__ == "__main__":
    main()
