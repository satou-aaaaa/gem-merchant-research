"""手の並べ方の一致を測る道具（R-022、scripts/r022_move_agreement.py）を確かめる。"""

import importlib.util
from pathlib import Path

import numpy as np

from gem_merchant import fast
from gem_merchant import fast_mcts as fm
from gem_merchant.game import new_game

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("r022", ROOT / "scripts/r022_move_agreement.py")
r022 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r022)


def _evals():
    return r022.load_evals(str(ROOT / "models/eval_champion.npy"), str(ROOT / "models/r018"))


def test_diff_of_matches_evaluate_w():
    # 1手先の評価を並べる式と、損失に使う「差」が同じ式であること（直線8・直線14・隠れ層）
    s = fast.from_state(new_game(3))
    buf = fast.new_buffer()
    for _ in range(12):
        n = fast.legal(s, buf)
        fast.apply(s, buf[n // 2])
    i = int(s[fast.TURN]) % 2
    x = np.empty(2 * fm.N_FEAT_X)
    fm.diff_features(s, i, x)
    for w in _evals().values():
        p = 1 / (1 + np.exp(-r022.diff_of(x, w) / 4))
        assert abs(p - fm.evaluate_w(s, i, w)) < 1e-9


def test_rank_moves_is_reproducible_and_does_not_touch_state():
    s = fast.from_state(new_game(5))
    before = s.copy()
    buf = fast.new_buffer()
    acts = fast.new_buffer()
    nr = fm.reduced(s, buf, acts)
    w = _evals()["champion"]
    a = r022.rank_moves(s, acts[:nr], w, 2, 11)
    b = r022.rank_moves(s, acts[:nr], w, 2, 11)
    assert np.array_equal(a, b)
    assert np.array_equal(s, before)
    assert ((a >= 0) & (a <= 1)).all()


def test_game_job_rows_and_summary():
    rows = r022.game_job((_evals(), 20, 20, 0, 1, 7))
    assert rows
    for r in rows:
        t = r["teach"]["t2000"]
        assert 0 <= t < r["n"]
        assert r["own"]["champion"] == t
        for v in r["ranks"].values():
            assert 0 <= v["t2000"] < r["n"]
    out = r022.summarize(rows, _evals(), "t2000")
    assert out["champion"]["own_search_agree"] == 1.0
    assert all(0 <= v["top1"] <= v["top3"] <= 1 for v in out.values())
