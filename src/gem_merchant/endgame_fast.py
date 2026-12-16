"""終盤の読み切りの速い版（numba）。考え方と前提は endgame.py と同じで、同じ局面で同じ区間を返す。

速いエンジン（fast.py）の局面の配列の上で、期待値つきミニマックスを区間 [下限, 上限] で読む。
- 手は agents.reduce_actions と同じく、10枚を超えたときの戻し方を1通りに減らす（金を残し、多い色から戻す）。
- 山札から出る札は、残りの札から等しい確率で出るとして平均する。
- 相手の伏せ予約は本当の札が分かっているものとして読む（神の目の上限）。

正解版（endgame.py）より約20倍速く、手番の数では届かない局面を読まずに切るので、二巡先まで読める。

    s = fast.from_state(state)
    r = judge(s, action, depth)   # endgame.judge と同じ形の dict か None
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .fast import (
    A_NOBLE,
    A_RET,
    A_SIZE,
    DECK,
    DECKN,
    DONE,
    K_BUY,
    K_RESERVE,
    MAX_ACTIONS,
    NOB,
    NOBLE_NEED,
    NOBN,
    P_BON,
    P_PTS,
    PASSES,
    PL,
    TURN,
    apply,
    legal,
    result,
    to_action,
)
from .game import MAX_TURNS, Action
from .rules import WIN_POINTS as _WIN

# stats の中身: 読んだ節点の数・枝刈りで切った数・節点の上限（0 は上限なし）・上限を超えたか（R-007）
_N_STATS = 4


@njit(cache=True)
def _terminal(s):
    r = result(s)
    if r < 0:
        return 0.5
    return 1.0 if r == 0 else 0.0


@njit(cache=True)
def _same_main(a, b):
    """戻し方を除いて同じ手か（種類・引数・貴族）。"""
    for j in range(4):
        if a[j] != b[j]:
            return False
    return a[A_NOBLE] == b[A_NOBLE]


@njit(cache=True)
def _ret_better(a, b):
    """戻し方 a が b より良いか（agents._ret_cost が小さい）。金を残し、多く戻せる色から。"""
    if a[A_RET + 5] != b[A_RET + 5]:
        return a[A_RET + 5] < b[A_RET + 5]
    for c in range(5):
        if a[A_RET + c] != b[A_RET + c]:
            return a[A_RET + c] > b[A_RET + c]
    return False


@njit(cache=True)
def reduced(s, out):
    """agents.reduce_actions(legal_actions) と同じ手を、同じ順で out に入れて数を返す。"""
    buf = np.empty((MAX_ACTIONS, A_SIZE), dtype=np.int32)
    n = legal(s, buf)
    m = 0
    for i in range(n):
        found = -1
        for j in range(m):
            if _same_main(buf[i], out[j]):
                found = j
                break
        if found < 0:
            out[m] = buf[i]
            m += 1
        elif _ret_better(buf[i], out[found]):
            out[found] = buf[i]
    return m


@njit(cache=True)
def _draw_level(s, a):
    """この手で山札から札が出るならそのレベル（0〜2）、出ないなら -1。"""
    if a[0] == K_RESERVE or (a[0] == K_BUY and a[3] == 0):
        lv = a[1] - 1
        if s[DECKN + lv] > 0:
            return lv
    return -1


@njit(cache=True)
def _cannot_end(s, depth):
    """depth 手番のうちに対局が終わりえないことが確かか（確かなときだけ True）。

    終わり方は 15点・打ち切りの手番・2人続けてパスの3つ。1手番で増える点は札の5点＋貴族3点まで。
    パスは合法手が無いときだけで、場のチップが残るうちは取る手があるので、チップの数で見積もる。
    """
    if s[TURN] + depth >= MAX_TURNS:
        return False
    bank = 0
    for c in range(5):
        bank += s[c]
    if bank <= 3 * depth:
        return False
    # 各人の残りの手番の数（手番の人は切り上げ、もう1人は切り捨て）
    cur = s[TURN] % 2
    for i in range(2):
        turns = (depth + 1) // 2 if i == cur else depth // 2
        b = PL[i]
        # 1手番で買える札は1枚（5点まで）、増えるボーナスも1つ。貴族はボーナスの不足が turns 以下なら来うる
        nobles = 0
        for k in range(s[NOBN]):
            nid = s[NOB + k]
            short = 0
            for c in range(5):
                short += max(0, NOBLE_NEED[nid, c] - s[b + P_BON + c])
            if short <= turns:
                nobles += 1
        gain = 5 * turns + 3 * min(nobles, turns)
        if s[b + P_PTS] + gain >= _WIN:
            return False
    return True


@njit  # 再帰する関数はキャッシュから読むと落ちる（numba 0.68）ので cache しない
def _solve(s, depth, stats):
    """先手から見た勝つ見込みの区間 (下限, 上限)。endgame.solve と同じ値。"""
    stats[0] += 1
    if s[DONE]:
        v = _terminal(s)
        return v, v
    if depth == 0:
        return 0.0, 1.0
    if s[PASSES] == 0 and _cannot_end(s, depth):
        stats[1] += 1
        return 0.0, 1.0
    acts = np.empty((MAX_ACTIONS, A_SIZE), dtype=np.int32)
    m = reduced(s, acts)
    # 買う手から読む（順は保ったまま）
    order = np.empty(m, dtype=np.int64)
    k = 0
    for i in range(m):
        if acts[i, 0] == K_BUY:
            order[k] = i
            k += 1
    for i in range(m):
        if acts[i, 0] != K_BUY:
            order[k] = i
            k += 1
    maxer = s[TURN] % 2 == 0
    sure = 1.0 if maxer else 0.0
    best_lo = -1.0 if maxer else 2.0
    best_hi = -1.0 if maxer else 2.0
    for t in range(m):
        a = acts[order[t]]
        lo, hi = _action_value(s, a, depth, stats)
        if maxer:
            best_lo = max(best_lo, lo)
            best_hi = max(best_hi, hi)
        else:
            best_lo = min(best_lo, lo)
            best_hi = min(best_hi, hi)
        if lo == sure and hi == sure:
            break
    return best_lo, best_hi


@njit  # 再帰する関数はキャッシュから読むと落ちる（numba 0.68）ので cache しない
def _action_value(s, a, depth, stats):
    """手 a を指したあとの区間。山札から出る札ごとに読んで平均する。"""
    lv = _draw_level(s, a)
    if depth == 1 or lv < 0:
        c = s.copy()
        apply(c, a)
        return _solve(c, depth - 1, stats)
    base = DECK[lv]
    dn = s[DECKN + lv]
    top = base + dn - 1
    lo_sum = 0.0
    hi_sum = 0.0
    for j in range(dn):
        c = s.copy()
        # j 番目の札を一番上（次に出る）にする
        x = c[base + j]
        c[base + j] = c[top]
        c[top] = x
        apply(c, a)
        lo, hi = _solve(c, depth - 1, stats)
        lo_sum += lo
        hi_sum += hi
    return lo_sum / dn, hi_sum / dn


@njit  # 再帰する関数はキャッシュから読むと落ちる（numba 0.68）ので cache しない
def action_values(s, depth):
    """根の各手（reduced の順）の区間と、読んだ節点の数。"""
    acts = np.empty((MAX_ACTIONS, A_SIZE), dtype=np.int32)
    m = reduced(s, acts)
    vals = np.empty((m, 2), dtype=np.float64)
    stats = np.zeros(_N_STATS, dtype=np.int64)
    for i in range(m):
        lo, hi = _action_value(s, acts[i], depth, stats)
        vals[i, 0] = lo
        vals[i, 1] = hi
    return acts[:m].copy(), vals, stats


# ---- 枝刈りつきの読み（R-007） ----
# 区間 [下限, 上限] は「読み切れない葉を 0 とした期待値つきミニマックスの値」と「1 とした値」の組なので、
# 2つを別々に、窓（alpha, beta）つきで読める。判定に要るのは窓の外か内かだけなので、要らない枝を読まずに切る。
# 手番の節点はふつうの αβ、山札の節点は Ballard の Star1（残りの札の値を 0〜1 と見て、平均が窓の外に出たら切る）。
# 返す値 v は fail-soft: v <= alpha なら本当の値 <= v、v >= beta なら本当の値 >= v、その間なら本当の値そのもの。
# 窓の中で返る値は、足す順まで全部読みと同じなので、浮動小数点でも全部読みと同じ値になる。

_EPS = 1e-9  # Star1 の窓を、丸めの誤差より十分大きく外側へ広げる幅


@njit  # 再帰する関数はキャッシュから読むと落ちる（numba 0.68）ので cache しない
def _ab(s, depth, unk, alpha, beta, stats, k):
    """先手から見た値（読み切れない葉を unk とする）を窓 (alpha, beta) で読む。

    k > 0 なら、山札の節点で残りの札のうち k 枚だけを読む見積もり（R-017、_action_ab を見る）。
    """
    stats[0] += 1
    if stats[2] > 0 and stats[0] > stats[2]:
        stats[3] = 1  # 節点の上限を超えた。ここから先の値は使わない（呼んだ側が捨てる）
        return unk
    if s[DONE]:
        return _terminal(s)
    if depth == 0:
        return unk
    if s[PASSES] == 0 and _cannot_end(s, depth):
        stats[1] += 1
        return unk
    acts = np.empty((MAX_ACTIONS, A_SIZE), dtype=np.int32)
    m = reduced(s, acts)
    order = np.empty(m, dtype=np.int64)
    k = 0
    for i in range(m):
        if acts[i, 0] == K_BUY:
            order[k] = i
            k += 1
    for i in range(m):
        if acts[i, 0] != K_BUY:
            order[k] = i
            k += 1
    if s[TURN] % 2 == 0:
        best = -1.0
        for t in range(m):
            v = _action_ab(s, acts[order[t]], depth, unk, max(alpha, best), beta, stats, k)
            best = max(best, v)
            if best >= beta:
                break
        return best
    best = 2.0
    for t in range(m):
        v = _action_ab(s, acts[order[t]], depth, unk, alpha, min(beta, best), stats, k)
        best = min(best, v)
        if best <= alpha:
            break
    return best


@njit  # 再帰する関数はキャッシュから読むと落ちる（numba 0.68）ので cache しない
def _action_ab(s, a, depth, unk, alpha, beta, stats, k):
    """手 a を指したあとの値を窓 (alpha, beta) で読む。山札から札が出るなら Star1 で平均する。

    k > 0 で残りの札が k 枚より多いときは、札を k 枚だけ選んで平均する（見積もり、R-017）。
    選ぶ札は局面と手の指紋で決まるので、同じ節点を何度読んでも同じ札になる（決まった1本の
    「間引いた木」を正確に読むことになり、judge の窓の読みがそのまま使える）。
    """
    lv = _draw_level(s, a)
    if depth == 1 or lv < 0:
        c = s.copy()
        apply(c, a)
        return _ab(c, depth - 1, unk, alpha, beta, stats, k)
    base = DECK[lv]
    dn = s[DECKN + lv]
    top = base + dn - 1
    n = dn
    picks = np.arange(dn)
    if 0 < k < dn:
        n = k
        h = _hash(s, 3) ^ np.uint64((a[0] << 8) | (a[1] << 4) | a[2])
        for i in range(k):  # 札の場所を k 個、重ならずに選ぶ（途中で止める Fisher-Yates）
            h = _mix(h)
            r = i + np.int64(h % np.uint64(dn - i))
            x = picks[i]
            picks[i] = picks[r]
            picks[r] = x
    total = 0.0
    for t in range(n):
        j = picks[t]
        rest = n - 1 - t  # まだ読んでいない札の数（値は 0〜1）
        lo_j = n * alpha - total - rest - n * _EPS
        hi_j = n * beta - total + n * _EPS
        c = s.copy()
        x = c[base + j]
        c[base + j] = c[top]
        c[top] = x
        apply(c, a)
        # 値は 0〜1 なので、子の窓は [0, 1] に収める（端で返った値は本当の値。0 と 1 で切れる）
        v = _ab(c, depth - 1, unk, max(lo_j, 0.0), min(hi_j, 1.0), stats, k)
        if v <= lo_j:
            return (total + v + rest) / n  # 残りが全部 1 でも alpha に届かない
        if v >= hi_j:
            return (total + v) / n  # 残りが全部 0 でも beta を超える
        total += v
    return total / n


def _value(
    s: np.ndarray,
    a: np.ndarray,
    depth: int,
    unk: float,
    alpha: float,
    beta: float,
    stats: np.ndarray,
) -> float:
    return float(_action_ab(s, a, depth, unk, alpha, beta, stats, 0))


class _OverBudget(Exception):
    """読んだ節点の数が上限を超えた（判定は出さない）。"""


def _judge_pruned(
    s: np.ndarray, chosen: Action, depth: int, max_nodes: int = 0, sample: int = 0
) -> dict | None:
    """judge と同じ判定を、窓つきの読みで出す（下の judge の説明を見る）。

    max_nodes > 0 なら、読んだ節点がそれを超えたところで読むのをやめ、{"verdict": "over"} を返す。
    上限を超えた読みの値は1つも使わないので、"best" と "mistake" の判定は上限なしと同じ。

    値は先手から見たもので、v0 は読み切れない葉を 0、v1 は 1 としたもの（区間の下限と上限）。
    窓 (0, 1) なら端に出ても本当の値（値は 0〜1 なので）。判定に要らない値は狭い窓で読む。
    """
    acts = np.empty((MAX_ACTIONS, A_SIZE), dtype=np.int32)
    m = int(reduced(s, acts))
    key = (chosen.kind, chosen.arg, chosen.noble)
    keys = [(a.kind, a.arg, a.noble) for a in (to_action(acts[i]) for i in range(m))]
    if key not in keys:
        return None
    idx = keys.index(key)
    others = [i for i in range(m) if i != idx]
    stats = np.zeros(_N_STATS, dtype=np.int64)
    stats[2] = max_nodes

    def value(i: int, unk: float, alpha: float, beta: float) -> float:
        v = float(_action_ab(s, acts[i], depth, unk, alpha, beta, stats, sample))
        if stats[3]:
            raise _OverBudget
        return v

    def out(r: dict) -> dict:
        r["nodes"] = int(stats[0])
        return r

    try:
        return _judge_window(s, idx, others, value, out)
    except _OverBudget:
        return {"verdict": "over", "loss_min": None, "nodes": int(stats[0])}


def _judge_window(s, idx, others, value, out) -> dict | None:
    if s[TURN] % 2 == 0:
        # 手番の人＝先手。悪手: 選んだ手の上限 c1 < ほかの手の下限の最大（選んだ手の下限は c1 以下なので要らない）
        c1 = value(idx, 1.0, 0.0, 1.0)
        best_lo = -1.0
        for i in others:
            a = max(c1, best_lo) - _EPS
            v = value(i, 0.0, a, 1.0)
            if v > a:  # 窓の中なので本当の値
                best_lo = max(best_lo, v)
        if c1 < best_lo:
            return out({"verdict": "mistake", "loss_min": best_lo - c1})
        # 最善: 選んだ手の下限 c0 >= どの手の上限（選んだ手自身の上限 c1 も含む）
        c0 = value(idx, 0.0, c1 - _EPS, 1.0)
        if not c0 >= c1:
            return None
        if c0 >= 1.0:  # 選んだ手で必ず勝つ。上限は 1 を超えないので、ほかの手を読むまでもない
            return out({"verdict": "best", "loss_min": 0.0})
        for i in others:
            v = value(i, 1.0, c0 - _EPS, c0 + _EPS)
            if v >= c0 + _EPS or (v > c0 - _EPS and not c0 >= v):
                return None
        return out({"verdict": "best", "loss_min": 0.0})
    # 手番の人＝後手。後手から見た区間は [1 - 上限, 1 - 下限] = [1 - v1, 1 - v0]
    c0 = value(idx, 0.0, 0.0, 1.0)
    c_hi = 1 - c0
    best_lo = -1.0
    low = c0  # 読んだほかの手の上限（先手から見て）の最小。これ以上の手は悪手の判定に効かない
    for i in others:
        b = low + _EPS
        v = value(i, 1.0, 0.0, b)
        if v < b:  # 窓の中なので本当の値
            low = min(low, v)
            best_lo = max(best_lo, 1 - v)
    if c_hi < best_lo:
        return out({"verdict": "mistake", "loss_min": best_lo - c_hi})
    c1 = value(idx, 1.0, 0.0, c0 + _EPS)
    if not (c1 < c0 + _EPS and 1 - c1 >= c_hi):
        return None
    c_lo = 1 - c1
    if c_lo >= 1.0:  # 後手が必ず勝つ（同じ理由で、ほかの手を読むまでもない）
        return out({"verdict": "best", "loss_min": 0.0})
    for i in others:
        v = value(i, 0.0, c1 - _EPS, c1 + _EPS)
        if v <= c1 - _EPS or (v < c1 + _EPS and not c_lo >= 1 - v):
            return None
    return out({"verdict": "best", "loss_min": 0.0})


def solve(s: np.ndarray, depth: int) -> tuple[float, float]:
    stats = np.zeros(_N_STATS, dtype=np.int64)
    lo, hi = _solve(s, depth, stats)
    return float(lo), float(hi)


def judge(
    s: np.ndarray, chosen: Action, depth: int, prune: bool = True, max_nodes: int = 0
) -> dict | None:
    """endgame.judge と同じ判定（chosen は正解版の手）。決着がつかないときは None。

    返す dict には、読んだ節点の数 nodes も入れる。prune=True（既定）は窓つきの読み（R-007）で、
    判定と loss_min は prune=False（根の区間を全部読む）と同じ。
    max_nodes > 0（prune=True のときだけ）は読む節点の上限で、超えたら {"verdict": "over"} を返す。
    """
    if prune:
        return _judge_pruned(s, chosen, depth, max_nodes)
    acts, vals, stats = action_values(s, depth)
    key = (chosen.kind, chosen.arg, chosen.noble)
    keys = [(a.kind, a.arg, a.noble) for a in map(to_action, acts)]
    if key not in keys:
        return None
    idx = keys.index(key)
    if s[TURN] % 2 == 1:  # 手番の人から見た区間にする
        vals = np.stack([1 - vals[:, 1], 1 - vals[:, 0]], axis=1)
    best_lo = float(vals[:, 0].max())
    best_hi = float(vals[:, 1].max())
    c_lo, c_hi = float(vals[idx, 0]), float(vals[idx, 1])
    nodes = int(stats[0])
    if c_hi < best_lo:
        return {"verdict": "mistake", "loss_min": best_lo - c_hi, "nodes": nodes}
    if c_lo >= best_hi:
        return {"verdict": "best", "loss_min": 0.0, "nodes": nodes}
    return None


def judge_sampled(
    s: np.ndarray, chosen: Action, depth: int, sample: int = 4, max_nodes: int = 0
) -> dict | None:
    """山札の節点で札を sample 枚だけ読んだ見積もりの判定（R-017）。正確な判定ではない。

    形は judge と同じ（"best"・"mistake"・"over"・None）。間引いた木の上では正確だが、本当の木の判定とは
    食い違うことがある（docs/EXPERIMENTS.md の R-017）。残りの札が sample 枚以下の節点は全部読む。
    """
    if sample < 1:
        raise ValueError("sample は1以上")
    return _judge_pruned(s, chosen, depth, max_nodes, sample)


def round_depth(s: np.ndarray) -> int:
    """この一巡の終わりまでの手番の数（先手番なら2、後手番なら1）。"""
    return 2 - int(s[TURN]) % 2


# ---- 置換表つきの読み（R-014） ----
# 山札から出る札の下は、札の入れ替えや手の順の入れ替えで同じ局面に何度も着く。judge は同じ根の手を窓を変えて何度も読む。
# そこで、局面（＋残りの手番の数＋読み切れない葉の値）ごとに「本当の値の下限と上限」を覚えて使い回す（置換表）。
# 札の出る順で同じ局面が別の配列にならないよう、山札はいつも札の番号の小さい順に並べ、出る札はその順に読む。
# こうすると局面の配列が同じなら足す順まで同じなので、覚えた「本当の値」は読み直した値と1ビットまで同じになる。
# 読みの結果は上の _ab と同じ値（足す順だけが違うので、丸めの差 1e-15 程度まで）で、判定は同じ（テストで確かめる）。

TT_BITS = 21  # 置換表の行の数は 2**21（約200万行、1行 48バイトで約100MB）
_TT_N_STATS = 6  # _N_STATS に、置換表で読まずに済んだ数・覚えた数を足す
_M1 = np.uint64(0x9E3779B97F4A7C15)
_M2 = np.uint64(0xBF58476D1CE4E5B9)
_M3 = np.uint64(0x94D049BB133111EB)


@njit(cache=True)
def _mix(x):
    """splitmix64 のまぜ方（64ビットの整数を、ばらけた64ビットにする）。"""
    x = x + _M1
    x = (x ^ (x >> np.uint64(30))) * _M2
    x = (x ^ (x >> np.uint64(27))) * _M3
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def _hash(s, seed):
    """局面の配列の64ビットの指紋（seed を変えると別の指紋）。"""
    h = np.uint64(seed)
    for i in range(s.shape[0]):
        h = _mix(h ^ np.uint64((i << 12) | ((s[i] + 1) & 0xFFF)))
    return h


@njit(cache=True)
def sort_decks(s):
    """山札を札の番号の小さい順に並べ替えた写しを返す（末尾が一番上）。読みの値は山札の順によらない。"""
    c = s.copy()
    for lv in range(3):
        base = DECK[lv]
        c[base : base + c[DECKN + lv]] = np.sort(c[base : base + c[DECKN + lv]])
    return c


def new_table(bits: int = TT_BITS) -> tuple[np.ndarray, np.ndarray]:
    """空の置換表。keys[:, 0] と keys[:, 1] は2つの指紋、keys[:, 2] は残りの手番の数×2＋葉の値（0 は空き）。

    vals[:, 0] と vals[:, 1] は本当の値の下限と上限、vals[:, 2] は一番良かった手の番号（reduced の順、次は先に読む）。
    """
    n = 1 << bits
    return np.zeros((n, 3), dtype=np.uint64), np.zeros((n, 3), dtype=np.float64)


@njit  # 再帰する関数はキャッシュから読むと落ちる（numba 0.68）ので cache しない
def _ab_tt(s, depth, unk, alpha, beta, stats, keys, vals):
    """_ab と同じ値を、置換表を使って読む（s の山札は小さい順に並んでいること）。"""
    stats[0] += 1
    if stats[2] > 0 and stats[0] > stats[2]:
        stats[3] = 1
        return unk
    if s[DONE]:
        return _terminal(s)
    if depth == 0:
        return unk
    if s[PASSES] == 0 and _cannot_end(s, depth):
        stats[1] += 1
        return unk
    h1 = _hash(s, 1)
    h2 = _hash(s, 2)
    tag = np.uint64(depth * 2 + (1 if unk > 0.5 else 0) + 2)
    slot = np.int64(h1 & np.uint64(keys.shape[0] - 1))
    same = keys[slot, 0] == h1 and keys[slot, 1] == h2
    hit = same and keys[slot, 2] == tag
    first = -1
    if same:  # 深さや葉の値が違っても、同じ局面で一番良かった手は先に読む価値がある
        first = np.int64(vals[slot, 2])
    if hit:
        lo = vals[slot, 0]
        hi = vals[slot, 1]
        if lo == hi or lo >= beta:
            stats[4] += 1
            return lo
        if hi <= alpha:
            stats[4] += 1
            return hi
    acts = np.empty((MAX_ACTIONS, A_SIZE), dtype=np.int32)
    m = reduced(s, acts)
    # 前に一番良かった手から読み、あとは買う手から（順は保ったまま）
    order = np.empty(m, dtype=np.int64)
    k = 0
    if 0 <= first < m:
        order[k] = first
        k += 1
    for i in range(m):
        if acts[i, 0] == K_BUY and i != first:
            order[k] = i
            k += 1
    for i in range(m):
        if acts[i, 0] != K_BUY and i != first:
            order[k] = i
            k += 1
    best_i = order[0]
    if s[TURN] % 2 == 0:
        best = -1.0
        for t in range(m):
            v = _action_ab_tt(
                s, acts[order[t]], depth, unk, max(alpha, best), beta, stats, keys, vals
            )
            if v > best:
                best = v
                best_i = order[t]
            if best >= beta:
                break
    else:
        best = 2.0
        for t in range(m):
            v = _action_ab_tt(
                s, acts[order[t]], depth, unk, alpha, min(beta, best), stats, keys, vals
            )
            if v < best:
                best = v
                best_i = order[t]
            if best <= alpha:
                break
    if stats[3]:
        return best  # 上限を超えた読みの値は覚えない
    # 返す値は fail-soft: best <= alpha なら上限、best >= beta なら下限、その間なら本当の値
    lo = best if best > alpha else 0.0
    hi = best if best < beta else 1.0
    if hit:  # 前に覚えた区間と重ねる
        lo = max(lo, vals[slot, 0])
        hi = min(hi, vals[slot, 1])
    keys[slot, 0] = h1
    keys[slot, 1] = h2
    keys[slot, 2] = tag
    vals[slot, 0] = lo
    vals[slot, 1] = hi
    vals[slot, 2] = best_i
    stats[5] += 1
    return best


@njit  # 再帰する関数はキャッシュから読むと落ちる（numba 0.68）ので cache しない
def _action_ab_tt(s, a, depth, unk, alpha, beta, stats, keys, vals):
    """_action_ab と同じ。山札の札は小さい順に読み、残りの山札も小さい順のままにする。"""
    lv = _draw_level(s, a)
    if depth == 1 or lv < 0:
        c = s.copy()
        apply(c, a)
        return _ab_tt(c, depth - 1, unk, alpha, beta, stats, keys, vals)
    base = DECK[lv]
    dn = s[DECKN + lv]
    top = base + dn - 1
    total = 0.0
    for j in range(dn):
        rest = dn - 1 - j
        lo_j = dn * alpha - total - rest - dn * _EPS
        hi_j = dn * beta - total + dn * _EPS
        c = s.copy()
        # j 番目の札を一番上にし、残りは順を保って詰める（小さい順のまま）
        x = c[base + j]
        for q in range(base + j, top):
            c[q] = c[q + 1]
        c[top] = x
        apply(c, a)
        v = _ab_tt(c, depth - 1, unk, max(lo_j, 0.0), min(hi_j, 1.0), stats, keys, vals)
        if v <= lo_j:
            return (total + v + rest) / dn
        if v >= hi_j:
            return (total + v) / dn
        total += v
    return total / dn


def judge_tt(
    s: np.ndarray,
    chosen: Action,
    depth: int,
    max_nodes: int = 0,
    table: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict | None:
    """judge(prune=True) と同じ判定を、置換表つきの読みで出す（R-014）。

    返す dict には nodes（読んだ節点の数）と tt_hits（置換表で読まずに済んだ節点の数）も入れる。
    table を渡すと、その置換表を使い回す（同じ局面の深さ違いの読みなど）。
    """
    s = sort_decks(s)
    acts = np.empty((MAX_ACTIONS, A_SIZE), dtype=np.int32)
    m = int(reduced(s, acts))
    key = (chosen.kind, chosen.arg, chosen.noble)
    keys_ = [(a.kind, a.arg, a.noble) for a in (to_action(acts[i]) for i in range(m))]
    if key not in keys_:
        return None
    idx = keys_.index(key)
    others = [i for i in range(m) if i != idx]
    stats = np.zeros(_TT_N_STATS, dtype=np.int64)
    stats[2] = max_nodes
    tk, tv = table if table is not None else new_table()

    def value(i: int, unk: float, alpha: float, beta: float) -> float:
        v = float(_action_ab_tt(s, acts[i], depth, unk, alpha, beta, stats, tk, tv))
        if stats[3]:
            raise _OverBudget
        return v

    def out(r: dict) -> dict:
        r["nodes"] = int(stats[0])
        r["tt_hits"] = int(stats[4])
        return r

    try:
        return _judge_window(s, idx, others, value, out)
    except _OverBudget:
        return {
            "verdict": "over",
            "loss_min": None,
            "nodes": int(stats[0]),
            "tt_hits": int(stats[4]),
        }


def judge_deepening(
    s: np.ndarray, chosen: Action, depths: list[int], max_nodes: int = 0
) -> dict | None:
    """浅い深さから順に読み、言い切れた（best か mistake）ところで止める（段階的な深さ、R-014）。

    深く読むほど区間は狭くなる（読み切れない葉の 0〜1 が本当の値に置き換わる）ので、浅い深さで出た判定は
    深い深さでも同じ。置換表は深さの間で使い回す（値は深さごとに別に覚え、手の順だけを引き継ぐ）。max_nodes は深さごとの上限。返す dict の depth は判定を出した深さ、
    nodes は全部の深さで読んだ節点の合計。どの深さでも言い切れなければ最後の深さの結果（None か over）。
    """
    total = 0
    r: dict | None = None
    table = new_table()  # 浅い読みで覚えた「一番良かった手」を、深い読みの手の順に使う
    for d in depths:
        r = judge_tt(s, chosen, d, max_nodes=max_nodes, table=table)
        if r is None:
            continue
        total += r["nodes"]
        r["nodes"] = total
        r["depth"] = d
        if r["verdict"] in ("best", "mistake"):
            return r
    return r
