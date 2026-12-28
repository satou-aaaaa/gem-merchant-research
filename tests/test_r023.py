"""手の比べ合いで評価を学ぶ道具（R-023、scripts/r023_rank_learning.py）を確かめる。"""

import importlib.util
from pathlib import Path

import numpy as np

from gem_merchant import fast
from gem_merchant import fast_mcts as fm
from gem_merchant.game import new_game

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("r023", ROOT / "scripts/r023_rank_learning.py")
r023 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r023)


def test_flat_of_matches_evaluate_w_on_successors():
    # 1手先の特徴に式をかけた「差」の並びが、探索と同じ evaluate_w の並びと同じであること
    s = fast.from_state(new_game(5))
    buf = fast.new_buffer()
    acts = fast.new_buffer()
    nr = fm.reduced(s, buf, acts)
    me = int(s[fast.TURN]) % 2
    champ = np.load(ROOT / "models/eval_champion.npy")
    for w in (champ, np.load(ROOT / "models/r018/candidate_linear.npy")):
        cols, b = r023.flat_of(w)
        f = r023.successor_features(s, acts[:nr], 1, 3)
        base = s.copy()
        r023._determinize_seeded(base, me, (3 * 7919) % (2**31))
        for j in range(nr):
            t = base.copy()
            fast.apply(t, acts[j])
            if t[fast.DONE]:
                continue
            p = 1 / (1 + np.exp(-(f[j, cols] @ b)))
            assert abs(p - fm.evaluate_w(t, me, w)) < 1e-9


def test_fit_rank_recovers_planted_direction():
    rng = np.random.default_rng(0)
    m = 2 * fm.N_FEAT_X
    true = rng.normal(size=m)
    rows = []
    for _ in range(400):
        f = rng.normal(size=(8, m))
        z = 3 * f @ true
        p = np.exp(z - z.max())
        p /= p.sum()
        rows.append({"F": f, "t": int(rng.choice(8, p=p))})
    cols = np.arange(m)
    b = r023.fit_rank(rows, cols, l2=0.1)
    cos = b @ true / np.linalg.norm(b) / np.linalg.norm(true)
    assert cos > 0.95
    assert r023.rank_loss(rows, cols, b) < r023.rank_loss(rows, cols, np.zeros(m))


def test_calibrate_keeps_direction_and_fits_scale():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2000, 3))
    b = np.array([1.0, -0.5, 0.2])
    y = (rng.random(2000) < 1 / (1 + np.exp(-2.0 * x @ b))).astype(float)
    c = r023.calibrate(x, y, b)
    assert 1.6 < c < 2.4


def test_game_job_rows():
    champ = np.load(ROOT / "models/eval_champion.npy")
    rows = r023.game_job((champ, 20, 20, 1, 7))
    assert rows
    for r in rows:
        assert r["F"].shape == (len(r["F"]), 2 * fm.N_FEAT_X)
        assert 0 <= r["t"] < len(r["F"])
        assert r["y"] in (0.0, 0.5, 1.0)
        assert r["game"] == 7
