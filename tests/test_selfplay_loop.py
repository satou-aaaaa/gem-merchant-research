"""自己対戦で評価の重みを学ぶループ（R-004、scripts/selfplay_loop.py）の部品を確かめる。"""

import importlib.util
import random
from pathlib import Path

import numpy as np
import pytest

from gem_merchant import fast, game
from gem_merchant import fast_mcts as fm
from gem_merchant.agents import make_agent

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("selfplay_loop", ROOT / "scripts/selfplay_loop.py")
loop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(loop)


def _states(n_games: int, seed0: int):
    agent = make_agent("greedy")
    for g in range(n_games):
        s = game.new_game(seed0 + g)
        rng = random.Random(seed0 + g)
        while not s.done:
            yield fast.from_state(s)
            acts = game.legal_actions(s)
            a = rng.choice(acts) if rng.random() < 0.3 else agent.act(s, rng)
            game.apply(s, a)


def test_hand_weights_give_hand_evaluation():
    n = 0
    for fs in _states(3, 500):
        for i in (0, 1):
            assert fm.evaluate_w(fs, i, fm.HAND_WEIGHTS) == pytest.approx(
                fm.evaluate(fs, i), abs=1e-12
            )
        n += 1
    assert n > 100


def test_diff_features_are_antisymmetric_and_split_by_phase():
    x0 = np.empty(2 * fm.N_FEAT)
    x1 = np.empty(2 * fm.N_FEAT)
    for fs in _states(2, 510):
        fm.diff_features(fs, 0, x0)
        fm.diff_features(fs, 1, x1)
        assert np.allclose(x0, -x1)
        a = fm.phase(fs)
        f0 = np.empty(fm.N_FEAT)
        f1 = np.empty(fm.N_FEAT)
        fm.features(fs, 0, f0)
        fm.features(fs, 1, f1)
        assert np.allclose(x0[: fm.N_FEAT] + x0[fm.N_FEAT :], f0 - f1)
        assert np.allclose(x0[fm.N_FEAT :], a * (f0 - f1))


def test_fit_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    true = np.array([1.0, -0.5, 0.0, 2.0])
    x = rng.normal(size=(20000, 4))
    y = (rng.random(20000) < 1 / (1 + np.exp(-(x @ true)))).astype(float)
    b = loop.fit(x, y)
    assert np.allclose(b, true, atol=0.08)
    assert loop.log_loss(x, y, b) < loop.log_loss(x, y, np.zeros(4))


def test_selfplay_records_positions_and_outcomes():
    x, y, capped = loop.play(fm.HAND_WEIGHTS, fm.HAND_WEIGHTS, 30, 7, True)
    assert x.shape == (len(y), 2 * fm.N_FEAT)
    assert set(np.unique(y)) <= {0.0, 0.5, 1.0}
    assert len(y) > 20
    assert isinstance(capped, bool)


def test_agent_with_weight_file_plays_legal_moves(tmp_path):
    p = tmp_path / "w.npy"
    np.save(p, fm.HAND_WEIGHTS * 1.5)
    agent = make_agent(f"fmcts100@{p}")
    assert np.allclose(agent.weights, fm.HAND_WEIGHTS * 1.5)
    rng = random.Random(0)
    s = game.new_game(42)
    for _ in range(30):
        if s.done:
            break
        a = agent.act(s, rng)
        assert a in game.legal_actions(s)
        game.apply(s, a)


def test_extended_features_keep_base_and_old_weights():
    """R-012: 足した特徴は後ろに付くだけで、8列の重みの評価は変わらない。"""
    x8 = np.empty(2 * fm.N_FEAT)
    x14 = np.empty(2 * fm.N_FEAT_X)
    w14 = np.zeros((2, fm.N_FEAT_X))
    w14[:, : fm.N_FEAT] = fm.HAND_WEIGHTS
    n = 0
    for fs in _states(2, 520):
        fm.diff_features(fs, 0, x8)
        fm.diff_features(fs, 0, x14)
        nb = fm.N_FEAT
        assert np.allclose(x14[:nb], x8[:nb])
        assert np.allclose(x14[fm.N_FEAT_X : fm.N_FEAT_X + nb], x8[nb:])
        f = np.empty(fm.N_FEAT_X)
        fm.features(fs, 0, f)
        assert 0 <= f[8] <= 15 and f[10] <= 1.0 and f[13] >= 0
        for i in (0, 1):
            assert fm.evaluate_w(fs, i, w14) == pytest.approx(fm.evaluate(fs, i), abs=1e-12)
        n += 1
    assert n > 50


def test_selfplay_records_extended_features():
    x, y, _ = loop.play(fm.HAND_WEIGHTS, fm.HAND_WEIGHTS, 30, 8, True, fm.N_FEAT_X)
    assert x.shape == (len(y), 2 * fm.N_FEAT_X)


def test_mlp_evaluation_is_symmetric_and_matches_numpy():
    """R-015: 隠れ層つきの評価は手番を入れ替えると 1−値 になり、学習側の式と同じ値になる。"""
    rng = np.random.default_rng(1)
    hid, m = 6, 2 * fm.N_FEAT_X
    w = rng.normal(0, 0.3, (hid + 2, m + 1))
    w[hid, hid:] = 0.0
    w[hid + 1, m] = 0.0
    x = np.empty(m)
    n = 0
    for fs in _states(2, 530):
        if fs[fast.DONE]:
            continue
        v0 = fm.evaluate_w(fs, 0, w)
        v1 = fm.evaluate_w(fs, 1, w)
        assert v0 + v1 == pytest.approx(1.0, abs=1e-12)
        fm.diff_features(fs, 0, x)
        z = loop._mlp_logits(
            x[None, :], w[:hid, :m], w[:hid, m], w[hid, :hid] / 4.0, x @ w[hid + 1, :m] / 4.0
        )[0][0]
        assert v0 == pytest.approx(1 / (1 + np.exp(-z)), abs=1e-12)
        n += 1
    assert n > 50


def test_fit_mlp_learns_nonlinear_target_better_than_linear():
    """直線では表せない目標（|x0| が大きいほど x1 の向きに勝つ）を隠れ層つきの方がよく学ぶ。"""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(8000, 4))
    z = 2.0 * x[:, 1] * np.abs(x[:, 0])
    y = (rng.random(8000) < 1 / (1 + np.exp(-z))).astype(float)
    w, info = loop.fit_mlp(x, y, 5, seed=0, epochs=150, lr=1e-2)
    assert w.shape == (7, 5)
    vi = info["val_index"]
    tr = np.ones(len(y), bool)
    tr[vi] = False
    lin = loop.log_loss(x[vi], y[vi], loop.fit(x[tr], y[tr]))
    assert loop.mlp_log_loss(x[vi], y[vi], w) < lin - 0.02


def test_agent_with_mlp_weights_plays_legal_moves(tmp_path):
    rng = np.random.default_rng(3)
    w = rng.normal(0, 0.2, (6, 2 * fm.N_FEAT + 1))
    p = tmp_path / "mlp.npy"
    np.save(p, w)
    agent = make_agent(f"fmcts100@{p}")
    assert agent.weights.shape == w.shape
    r = random.Random(0)
    s = game.new_game(43)
    for _ in range(20):
        if s.done:
            break
        a = agent.act(s, r)
        assert a in game.legal_actions(s)
        game.apply(s, a)


def test_selfplay_root_values_are_probabilities_or_missing():
    _x, y, _capped, v = loop.play(fm.HAND_WEIGHTS, fm.HAND_WEIGHTS, 50, 11, True, values=True)
    assert v.shape == y.shape
    has = v >= 0
    assert has.sum() > len(v) // 2
    assert np.all((v[has] >= 0) & (v[has] <= 1))
    assert np.all(v[~has] == -1)


def test_mix_target_blends_outcome_and_search_value():
    y = np.array([1.0, 0.0, 0.5, 1.0])
    v = np.array([0.6, 0.2, 0.5, -1.0])
    assert np.allclose(loop.mix_target(y, v, 1.0), y)
    assert np.allclose(loop.mix_target(y, v, 0.0), [0.6, 0.2, 0.5, 1.0])
    assert np.allclose(loop.mix_target(y, v, 0.5), [0.8, 0.1, 0.5, 1.0])


def test_fit_mlp_uses_given_validation_mask():
    """val_mask を渡すと、その局面だけで検証の損失を測る（R-018 で学ぶ局面の数を変えて同じ検証で比べる）。"""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(600, 4))
    y = (x[:, 0] + rng.normal(size=600) > 0).astype(float)
    mask = np.zeros(600, bool)
    mask[-100:] = True
    w, info = loop.fit_mlp(x, y, 3, seed=0, epochs=5, val_mask=mask)
    assert sorted(info["val_index"]) == list(range(500, 600))
    assert info["val_loss"] == pytest.approx(loop.mlp_log_loss(x[mask], y[mask], w), abs=1e-3)
