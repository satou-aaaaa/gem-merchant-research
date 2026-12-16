"""終盤の読み切りの速い版（endgame_fast.py）が、正解版（endgame.py）と同じ値・同じ判定を返すか。"""

import random

import pytest

from gem_merchant import endgame, fast, game
from gem_merchant import endgame_fast as ef
from gem_merchant.agents import make_agent, reduce_actions
from gem_merchant.game import BUY, TAKE3

from .test_endgame import _rich_state


def _late_states(n_games: int, seed0: int, min_points: int):
    """greedy 同士で指し、誰かが min_points 点以上の局面と、そこで greedy が選んだ手を返す。"""
    agent = make_agent("greedy")
    for g in range(n_games):
        s = game.new_game(seed0 + g)
        rng = random.Random(seed0 + g)
        while not s.done:
            a = agent.act(s, rng)
            if max(p.points for p in s.players) >= min_points:
                yield s.clone(), a
            game.apply(s, a)


def test_reduced_matches_reduce_actions():
    buf = fast.new_buffer()
    for s, _ in _late_states(3, 500, 0):
        m = ef.reduced(fast.from_state(s), buf)
        assert [fast.to_action(buf[i]) for i in range(m)] == reduce_actions(
            s, game.legal_actions(s)
        )


def _check_against_reference(n_games: int, seed0: int, min_points: int, extra: int) -> int:
    n = 0
    for s, a in _late_states(n_games, seed0, min_points):
        fs = fast.from_state(s)
        d = endgame.round_depth(s)
        assert ef.round_depth(fs) == d
        assert ef.solve(fs, d + extra) == endgame.solve(s, d + extra)
        r = ef.judge(fs, a, d)
        if r is not None:
            r.pop("nodes")
        assert r == endgame.judge(s, a, d)
        n += 1
    return n


def test_solve_and_judge_match_reference():
    assert _check_against_reference(3, 2000, 9, 0) > 20


@pytest.mark.slow
def test_solve_matches_reference_one_more_turn():
    assert _check_against_reference(2, 2000, 9, 1) > 10


def test_hand_made_positions():
    s = _rich_state()
    fs = fast.from_state(s)
    buy = next(a for a in game.legal_actions(s) if a.kind == BUY and a.arg == ("board", 1, 0))
    take = next(a for a in game.legal_actions(s) if a.kind == TAKE3)
    assert ef.judge(fs, buy, 2)["verdict"] == "best"
    assert ef.solve(fs, 2)[0] == 1.0
    assert ef.solve(fs, 4) == (1.0, 1.0)
    r = ef.judge(fs, take, 2)
    if r is not None:
        r.pop("nodes")
    assert r == endgame.judge(s, take, 2)


def test_far_from_the_end_is_cut_without_reading():
    fs = fast.from_state(game.new_game(0))  # 0点どうし。4手番では誰も15点に届かない
    acts, vals, stats = ef.action_values(fs, 4)
    assert (vals[:, 0] == 0).all() and (vals[:, 1] == 1).all()
    assert stats[0] == stats[1] >= len(acts)  # 根の各手のすぐ下で、読まずに切れている


def _check_pruned_matches_full(n_games: int, seed0: int, extra: int) -> tuple[int, int, int]:
    """枝刈りつきの判定（R-007）が、根の区間を全部読む判定と同じか。判定の数と読んだ節点の数を返す。"""
    decided = full_nodes = pruned_nodes = 0
    for s, a in _late_states(n_games, seed0, 9):
        fs = fast.from_state(s)
        d = ef.round_depth(fs) + extra
        full = ef.judge(fs, a, d, prune=False)
        pruned = ef.judge(fs, a, d)
        if full is not None:
            full_nodes += full.pop("nodes")
            pruned_nodes += pruned.pop("nodes")
            decided += 1
        assert pruned == full, (s.turn, full, pruned)
    return decided, full_nodes, pruned_nodes


def test_pruned_judge_matches_full():
    decided, _, _ = _check_pruned_matches_full(4, 2000, 0)
    assert decided >= 5
    decided, _, _ = _check_pruned_matches_full(2, 5000, 1)
    assert decided >= 3


@pytest.mark.slow
def test_pruned_judge_matches_full_two_rounds_and_reads_less():
    decided, full_nodes, pruned_nodes = _check_pruned_matches_full(4, 7000, 2)
    assert decided >= 8
    assert pruned_nodes < full_nodes / 2


def test_pruned_sure_win_and_loss():
    s = _rich_state()
    fs = fast.from_state(s)
    buy = next(a for a in game.legal_actions(s) if a.kind == BUY and a.arg == ("board", 1, 0))
    for d in (2, 4):
        assert ef.judge(fs, buy, d)["verdict"] == "best"
        r = ef.judge(fs, buy, d, prune=False)
        assert r["verdict"] == "best"


def test_node_budget_never_changes_a_verdict():
    """節点の上限（R-007）: 上限内で出た判定は上限なしと同じ。超えたら "over" を返し、判定はしない。"""
    seen_over = seen_same = 0
    for s, a in _late_states(2, 2000, 9):
        fs = fast.from_state(s)
        d = ef.round_depth(fs) + 1
        full = ef.judge(fs, a, d)
        for budget in (50, 2000):
            r = ef.judge(fs, a, d, max_nodes=budget)
            if r is not None and r["verdict"] == "over":
                assert r["nodes"] > budget
                seen_over += 1
                continue
            if r is not None:
                assert r["nodes"] <= budget
                r.pop("nodes")
                f = dict(full)
                f.pop("nodes")
                assert r == f
            else:
                assert full is None
            seen_same += 1
    assert seen_over >= 3 and seen_same >= 3


def _check_tt_matches(n_games: int, seed0: int, extra: int) -> tuple[int, int, int]:
    """置換表つきの判定（R-014）が、置換表なしの枝刈りの判定と同じか。判定の数と読んだ節点の数を返す。

    山札を読む順（小さい順）だけが違うので、損の値は丸めの差（1e-12）まで同じとみる。
    """
    decided = plain_nodes = tt_nodes = 0
    for s, a in _late_states(n_games, seed0, 9):
        fs = fast.from_state(s)
        d = ef.round_depth(fs) + extra
        plain = ef.judge(fs, a, d)
        tt = ef.judge_tt(fs, a, d)
        assert (plain is None) == (tt is None), (s.turn, plain, tt)
        if plain is None:
            continue
        assert tt["verdict"] == plain["verdict"], (s.turn, plain, tt)
        assert tt["loss_min"] == pytest.approx(plain["loss_min"], abs=1e-12)
        plain_nodes += plain["nodes"]
        tt_nodes += tt["nodes"]
        decided += 1
    return decided, plain_nodes, tt_nodes


def test_tt_judge_matches_plain():
    decided, _, _ = _check_tt_matches(4, 2000, 0)
    assert decided >= 5
    decided, _, _ = _check_tt_matches(2, 5000, 1)
    assert decided >= 3


@pytest.mark.slow
def test_tt_judge_matches_plain_two_rounds():
    # 置換表で読む節点はほとんど減らない（R-014: 288局面で −5%）ので、判定が同じことだけを確かめる
    decided, _, _ = _check_tt_matches(3, 7000, 2)
    assert decided >= 4


def test_deck_order_does_not_change_the_value():
    """山札の順を入れ替えても、置換表つきの判定は同じ（山札は小さい順に並べ直して読む）。"""
    seen = 0
    for s, a in _late_states(4, 2000, 9):
        fs = fast.from_state(s)
        d = ef.round_depth(fs) + 1
        r = ef.judge_tt(fs, a, d)
        if r is None:
            continue
        shuffled = fs.copy()
        for lv in range(3):
            base = fast.DECK[lv]
            n = shuffled[fast.DECKN + lv]
            shuffled[base : base + n] = shuffled[base : base + n][::-1].copy()
        assert ef.judge_tt(shuffled, a, d) == r
        seen += 1
    assert seen >= 3


def test_deepening_stops_at_the_first_verdict():
    """段階的な深さ（R-014）: 浅い深さで言い切れたらそこで止め、判定はその深さだけで読んだものと同じ。"""
    seen_shallow = 0
    for s, a in _late_states(4, 2000, 9):
        fs = fast.from_state(s)
        d = ef.round_depth(fs)
        r = ef.judge_deepening(fs, a, [d, d + 1])
        shallow = ef.judge_tt(fs, a, d)
        if shallow is not None and shallow["verdict"] in ("best", "mistake"):
            assert r["depth"] == d and r["verdict"] == shallow["verdict"]
            seen_shallow += 1
        else:
            deep = ef.judge_tt(fs, a, d + 1)
            if deep is None:
                assert r is None
            else:
                assert r["verdict"] == deep["verdict"]
    assert seen_shallow >= 3


def test_tt_node_budget_never_changes_a_verdict():
    seen_over = 0
    for s, a in _late_states(2, 2000, 9):
        fs = fast.from_state(s)
        d = ef.round_depth(fs) + 1
        full = ef.judge_tt(fs, a, d)
        r = ef.judge_tt(fs, a, d, max_nodes=50)
        if r is not None and r["verdict"] == "over":
            seen_over += 1
            continue
        assert (r is None) == (full is None)
        if r is not None:
            assert r["verdict"] == full["verdict"]
    assert seen_over >= 3


def test_sampled_judge_with_enough_cards_is_exact():
    """札を読む数が山札より多ければ、見積もり（R-017）は全部読む判定と同じ（節点の数まで）。"""
    seen = 0
    for s, a in _late_states(3, 2000, 9):
        fs = fast.from_state(s)
        d = ef.round_depth(fs) + 1
        full = ef.judge(fs, a, d)
        est = ef.judge_sampled(fs, a, d, sample=99)
        assert est == full
        seen += full is not None
    assert seen >= 3


def test_sampled_judge_is_repeatable_and_reads_less():
    """見積もりは同じ局面で何度読んでも同じで、札を絞るほど読む節点は減る（増えない）。"""
    full_nodes = est_nodes = 0
    for s, a in _late_states(2, 2000, 9):
        fs = fast.from_state(s)
        d = ef.round_depth(fs) + 1
        est = ef.judge_sampled(fs, a, d, sample=2)
        assert ef.judge_sampled(fs.copy(), a, d, sample=2) == est
        full = ef.judge(fs, a, d)
        if est is not None and full is not None:
            full_nodes += full["nodes"]
            est_nodes += est["nodes"]
    assert 0 < est_nodes < full_nodes
    with pytest.raises(ValueError):
        ef.judge_sampled(fs, a, d, sample=0)
