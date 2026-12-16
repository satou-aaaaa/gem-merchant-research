"""山札の札を一部だけ読む見積もりの判定（R-017）を、全部読む判定と同じ局面で比べる。

endgame_check.py と同じ局面（AI どうしの対局で、誰かが --min-points 点以上の手番）で、手番ごとに
- 二巡先（一巡の終わり＋2手番）を全部読んだ判定（枝刈りつき、上限なし）
- 二巡先を札 K 枚だけ読んだ見積もりの判定（--samples の各 K）
- 三巡先（＋4手番）を札 K 枚だけ読んだ見積もりの判定（--max-nodes の上限つき）
- --exact-deep を付けると、三巡先を全部読んだ判定（上限つき、R-007 と同じ）も
を出し、rows.jsonl（手番ごと）と summary.txt（食い違いの数・言い切れた数・秒数）に書く。

    python scripts/sample_check.py mcts400 --games 24 --samples 4 8 --workers 4 --max-nodes 20000000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gem_merchant import fast, game
from gem_merchant.agents import make_agent
from gem_merchant.endgame_fast import judge, judge_sampled, round_depth

DECIDED = ("best", "mistake")


def _timed(f, *args, **kw) -> tuple[dict | None, float]:
    t = time.time()
    r = f(*args, **kw)
    return r, round(time.time() - t, 3)


def _verdict(r: dict | None) -> str:
    return "none" if r is None else r["verdict"]


def play_one(args: tuple) -> list[dict]:
    agent_name, seed, min_points, samples, max_nodes, exact_deep = args
    agent = make_agent(agent_name)
    s = game.new_game(seed)
    rng = random.Random(seed)
    rows = []
    while not s.done:
        a = agent.act(s, rng)
        if max(p.points for p in s.players) >= min_points:
            fs = fast.from_state(s)
            d = round_depth(fs)
            row: dict = {"seed": seed, "turn": s.turn}
            r, sec = _timed(judge, fs, a, d + 2)
            row["exact2"] = _verdict(r)
            row["exact2_sec"] = sec
            for k in samples:
                r, sec = _timed(judge_sampled, fs, a, d + 2, k)
                row[f"s{k}_2"] = _verdict(r)
                row[f"s{k}_2_sec"] = sec
                r, sec = _timed(judge_sampled, fs, a, d + 4, k, max_nodes=max_nodes)
                row[f"s{k}_4"] = _verdict(r)
                row[f"s{k}_4_sec"] = sec
            if exact_deep:
                r, sec = _timed(judge, fs, a, d + 4, max_nodes=max_nodes)
                row["exact4"] = _verdict(r)
                row["exact4_sec"] = sec
            rows.append(row)
        game.apply(s, a)
    return rows


def _agree(rows: list[dict], exact: str, est: str) -> tuple[int, int, int, int]:
    """正確な判定が出た手のうち、見積もりが同じ・逆（最善⇔悪手）・言い切れない・打ち切りの数。"""
    same = flip = undecided = over = 0
    for r in rows:
        if r.get(exact) not in DECIDED:
            continue
        v = r[est]
        if v == r[exact]:
            same += 1
        elif v in DECIDED:
            flip += 1
        elif v == "over":
            over += 1
        else:
            undecided += 1
    return same, flip, undecided, over


def summarize(rows: list[dict], samples: list[int], exact_deep: bool) -> list[str]:
    lines = [f"調べた手 {len(rows)}"]

    def counts(key: str) -> str:
        best = sum(r[key] == "best" for r in rows)
        bad = sum(r[key] == "mistake" for r in rows)
        over = sum(r[key] == "over" for r in rows)
        secs = [r[key + "_sec"] for r in rows]
        return (
            f"{key}: 最善 {best}・悪手 {bad}・打ち切り {over}・"
            f"1局面の秒数 中央値 {statistics.median(secs):.2f}・最大 {max(secs):.1f}・合計 {sum(secs):.0f}"
        )

    keys = ["exact2"] + [f"s{k}_{d}" for k in samples for d in (2, 4)]
    if exact_deep:
        keys.append("exact4")
    lines += [counts(k) for k in keys]
    pairs = [("exact2", f"s{k}_2") for k in samples] + [("exact2", f"s{k}_4") for k in samples]
    if exact_deep:
        pairs += [("exact4", f"s{k}_4") for k in samples]
    for ex, est in pairs:
        same, flip, und, over = _agree(rows, ex, est)
        lines.append(
            f"{ex} で言い切れた手 → {est}: 同じ {same}・逆 {flip}・言い切れない {und}・打ち切り {over}"
        )
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("agent")
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--min-points", type=int, default=9)
    ap.add_argument("--samples", type=int, nargs="+", default=[4], help="山札の節点で読む札の数")
    ap.add_argument("--max-nodes", type=int, default=20_000_000, help="三巡先の1局面の節点の上限")
    ap.add_argument("--exact-deep", action="store_true", help="三巡先を全部読む判定も出す（重い）")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=os.environ.get("RESEARCH_OUT"))
    args = ap.parse_args()
    t = time.time()
    jobs = [
        (args.agent, args.seed + g, args.min_points, args.samples, args.max_nodes, args.exact_deep)
        for g in range(args.games)
    ]
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "rows.jsonl").write_text("", encoding="utf-8")
    rows: list[dict] = []
    with Pool(args.workers) as pool:
        for game_rows in pool.imap_unordered(play_one, jobs, chunksize=1):
            rows.extend(game_rows)
            if out:
                with open(out / "rows.jsonl", "a", encoding="utf-8") as f:
                    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in game_rows)
    rows.sort(key=lambda r: (r["seed"], r["turn"]))
    lines = summarize(rows, args.samples, args.exact_deep)
    lines.append(f"（{time.time() - t:.0f}秒）")
    print("\n".join(lines))
    if out:
        (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
