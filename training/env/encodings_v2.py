"""
编码 V2：面向强 AI 的状态 / 动作特征（两副牌 4 人斗地主）。

设计要点
- 全部以「当前出牌人」为视角，座位用相对位置 rel = (seat - current) % 4
  （0=自己，1=下家，2=对家，3=上家），网络不需要关心绝对座位。
- 记牌：已出牌（按相对座位分开统计）+ 「未知牌」(别人手里还剩的牌，总牌-自己手牌-已出牌)。
- 出牌历史：最近 HISTORY_LEN 手（含 PASS），最新的在前。
- 动作特征带「出完后剩余手牌」「是否拆炸弹」等关键信息，评分网络无需自己推理。
- 所有计数按该点数的最大张数归一化到 [0,1]（普通牌 8 张，王 2 张）。

维度常量见模块底部；STATE_LAYOUT / ACTION_LAYOUT 给出各字段切片，供前端移植与测试对照。
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from rules.engine import RANK_ORDER, GameState, HandType, Move

NUM_RANKS = len(RANK_ORDER)  # 15
HISTORY_LEN = 8
HAND_SIZE = 33  # 地主初始手牌数（25 + 8 张底牌）
TOTAL_CARDS = 108

HAND_TYPE_ORDER: List[HandType] = [
    HandType.PASS_MOVE,
    HandType.SINGLE,
    HandType.PAIR,
    HandType.TRIPLE,
    HandType.TRIPLE_WITH_ONE,
    HandType.TRIPLE_WITH_PAIR,
    HandType.STRAIGHT,
    HandType.DOUBLE_STRAIGHT,
    HandType.TRIPLE_STRAIGHT,
    HandType.BOMB,
    HandType.ROCKET,
]
NUM_TYPES = len(HAND_TYPE_ORDER)  # 11
_TYPE_INDEX = {t: i for i, t in enumerate(HAND_TYPE_ORDER)}
_RANK_INDEX = {r: i for i, r in enumerate(RANK_ORDER)}

# 每个点数在两副牌中的总张数
MAX_COUNT = np.array([2.0 if r in ("BJ", "RJ") else 8.0 for r in RANK_ORDER], dtype=np.float32)

_HIST_SLOT = 4 + NUM_RANKS + 1  # 相对座位 one-hot + 牌面计数 + pass 标记


def _build_layout() -> Tuple[Dict[str, slice], int]:
    fields = [
        ("hand", NUM_RANKS),
        ("hand_ge", 4 * NUM_RANKS),  # 自己手牌各点数 >=1, >=2, >=3, >=4 指示
        ("unseen", NUM_RANKS),
        ("played_rel", 4 * NUM_RANKS),
        ("bottom_cards", NUM_RANKS),
        ("cards_left_rel", 4),
        ("landlord_rel", 4),
        ("last_counts", NUM_RANKS),
        ("last_type", NUM_TYPES),
        ("last_player_rel", 4),
        ("last_is_teammate", 1),
        ("is_new_round", 1),
        ("consecutive_passes", 1),
        ("bombs_played_rel", 4),
        ("progress", 1),
        ("history", HISTORY_LEN * _HIST_SLOT),
    ]
    layout: Dict[str, slice] = {}
    off = 0
    for name, size in fields:
        layout[name] = slice(off, off + size)
        off += size
    return layout, off


STATE_LAYOUT, STATE_DIM = _build_layout()

ACTION_LAYOUT: Dict[str, slice] = {
    "type": slice(0, NUM_TYPES),
    "counts": slice(NUM_TYPES, NUM_TYPES + NUM_RANKS),
    "remaining": slice(NUM_TYPES + NUM_RANKS, NUM_TYPES + 2 * NUM_RANKS),
    "scalars": slice(NUM_TYPES + 2 * NUM_RANKS, NUM_TYPES + 2 * NUM_RANKS + 7),
}
# scalars: [size/27, left/27, is_pass, is_out, top_rank_value/17, bomb_len/8, breaks_bomb]
ACTION_DIM = NUM_TYPES + 2 * NUM_RANKS + 7


_INV_MAX_COUNT = 1.0 / MAX_COUNT
_INV_HAND_SIZE = 1.0 / HAND_SIZE


def _counts(cards: Sequence[str]) -> np.ndarray:
    v = np.zeros(NUM_RANKS, dtype=np.float32)
    ri = _RANK_INDEX
    for c in cards:
        v[ri[c]] += 1.0
    return v


def _rel(seat: int, cur: int) -> int:
    return (seat - cur) % 4


def build_state_v2(
    state: GameState,
    played_abs: np.ndarray | None = None,
    bombs_abs: np.ndarray | None = None,
) -> np.ndarray:
    """将规则层完整状态编码为「当前出牌人视角」的状态向量，shape=(STATE_DIM,)。

    可选传入按绝对座位增量维护的 played_abs (4,15) 和 bombs_abs (4,) 以避免每步遍历全历史。
    """
    cur = state.current_player
    out = np.zeros(STATE_DIM, dtype=np.float32)

    hand = _counts(state.players[cur].hand_cards)

    if played_abs is not None and bombs_abs is not None:
        if cur == 0:
            played_rel = played_abs
            bombs_rel = bombs_abs
        else:
            played_rel = np.roll(played_abs, -cur, axis=0)
            bombs_rel = np.roll(bombs_abs, -cur)
        played_total = played_abs.sum(axis=0)
    else:
        played_rel = np.zeros((4, NUM_RANKS), dtype=np.float32)
        bombs_rel = np.zeros(4, dtype=np.float32)
        for seat, mv in state.history:
            if mv.is_pass or not mv.cards:
                continue
            r = (seat - cur) % 4
            ri = _RANK_INDEX
            for card in mv.cards:
                played_rel[r, ri[card]] += 1.0
            if mv.hand_type in (HandType.BOMB, HandType.ROCKET):
                bombs_rel[r] += 1.0
        played_total = played_rel.sum(axis=0)

    unseen = np.maximum(MAX_COUNT - hand - played_total, 0.0)

    inv_mc = _INV_MAX_COUNT
    out[STATE_LAYOUT["hand"]] = hand * inv_mc
    hg = out[STATE_LAYOUT["hand_ge"]].reshape(4, NUM_RANKS)
    hg[0] = hand >= 1.0
    hg[1] = hand >= 2.0
    hg[2] = hand >= 3.0
    hg[3] = hand >= 4.0
    out[STATE_LAYOUT["unseen"]] = unseen * inv_mc
    out[STATE_LAYOUT["played_rel"]] = (played_rel * inv_mc).reshape(-1)
    if state.bottom_cards:
        out[STATE_LAYOUT["bottom_cards"]] = _counts(state.bottom_cards) * inv_mc

    left_sl = STATE_LAYOUT["cards_left_rel"].start
    players = state.players
    for seat in range(4):
        out[left_sl + ((seat - cur) & 3)] = len(players[seat].hand_cards) * _INV_HAND_SIZE

    out[STATE_LAYOUT["landlord_rel"].start + ((state.landlord_id - cur) & 3)] = 1.0

    last = state.last_move
    new_round = last is None or last.is_pass
    if not new_round:
        out[STATE_LAYOUT["last_counts"]] = _counts(last.cards) * inv_mc
        ti = _TYPE_INDEX.get(last.hand_type)
        if ti is not None:
            out[STATE_LAYOUT["last_type"].start + ti] = 1.0
        lp = state.last_move_player
        if lp is not None:
            lr = (lp - cur) & 3
            out[STATE_LAYOUT["last_player_rel"].start + lr] = 1.0
            if lp != cur and players[lp].role == players[cur].role:
                out[STATE_LAYOUT["last_is_teammate"]] = 1.0
    out[STATE_LAYOUT["is_new_round"]] = 1.0 if new_round else 0.0
    out[STATE_LAYOUT["consecutive_passes"]] = state.consecutive_passes * (1.0 / 3.0)
    out[STATE_LAYOUT["bombs_played_rel"]] = np.minimum(bombs_rel * 0.25, 1.0)
    out[STATE_LAYOUT["progress"]] = float(played_total.sum()) * (1.0 / TOTAL_CARDS)

    hist = out[STATE_LAYOUT["history"]].reshape(HISTORY_LEN, _HIST_SLOT)
    history = state.history
    h_len = len(history)
    n_rec = HISTORY_LEN if h_len >= HISTORY_LEN else h_len
    ri = _RANK_INDEX
    for i in range(n_rec):
        seat, mv = history[h_len - 1 - i]
        hist[i, (seat - cur) & 3] = 1.0
        if mv.is_pass or not mv.cards:
            hist[i, 4 + NUM_RANKS] = 1.0
        else:
            row = hist[i, 4 : 4 + NUM_RANKS]
            for card in mv.cards:
                row[ri[card]] += 1.0
            row *= inv_mc
    return out


def build_action_features_v2(state: GameState, moves: Sequence[Move]) -> np.ndarray:
    """为当前出牌人的每个合法出牌构造特征（向量化），shape=(len(moves), ACTION_DIM)。"""
    n_moves = len(moves)
    out = np.zeros((n_moves, ACTION_DIM), dtype=np.float32)
    if n_moves == 0:
        return out

    cur = state.current_player
    hand = _counts(state.players[cur].hand_cards)
    hand_n = float(hand.sum())
    has_bomb_rank = hand >= 4.0

    counts_mat = np.zeros((n_moves, NUM_RANKS), dtype=np.float32)
    is_pass_arr = np.zeros(n_moves, dtype=np.float32)
    is_bomb_mask = np.zeros(n_moves, dtype=bool)
    is_pure_bomb = np.zeros(n_moves, dtype=np.float32)
    top_arr = np.zeros(n_moves, dtype=np.float32)

    ri = _RANK_INDEX
    ti_map = _TYPE_INDEX
    ht_bomb = HandType.BOMB
    ht_rocket = HandType.ROCKET
    inv_17 = 1.0 / 17.0

    for i, mv in enumerate(moves):
        ht = mv.hand_type
        ti = ti_map.get(ht)
        if ti is not None:
            out[i, ti] = 1.0
        cards = mv.cards
        if mv.is_pass or not cards:
            is_pass_arr[i] = 1.0
            continue
        row = counts_mat[i]
        max_idx = -1
        for x in cards:
            idx = ri[x]
            row[idx] += 1.0
            if idx > max_idx:
                max_idx = idx
        top_arr[i] = (max_idx + 3.0) * inv_17
        if ht == ht_bomb:
            is_bomb_mask[i] = True
            is_pure_bomb[i] = 1.0
        elif ht == ht_rocket:
            is_bomb_mask[i] = True

    inv_mc = _INV_MAX_COUNT
    out[:, ACTION_LAYOUT["counts"]] = counts_mat * inv_mc
    out[:, ACTION_LAYOUT["remaining"]] = np.maximum(hand[None, :] - counts_mat, 0.0) * inv_mc

    sizes = counts_mat.sum(axis=1)
    lefts = hand_n - sizes
    s = ACTION_LAYOUT["scalars"].start
    out[:, s + 0] = sizes * _INV_HAND_SIZE
    out[:, s + 1] = lefts * _INV_HAND_SIZE
    out[:, s + 2] = is_pass_arr
    out[:, s + 3] = ((is_pass_arr == 0.0) & (lefts == 0.0)).astype(np.float32)
    out[:, s + 4] = top_arr
    out[:, s + 5] = (sizes * 0.125) * is_pure_bomb
    if has_bomb_rank.any():
        breaks = (counts_mat[:, has_bomb_rank] > 0.0).any(axis=1)
        breaks &= is_pass_arr == 0.0
        breaks &= ~is_bomb_mask
        out[:, s + 6] = breaks.astype(np.float32)
    return out


__all__ = [
    "NUM_RANKS",
    "HISTORY_LEN",
    "HAND_SIZE",
    "NUM_TYPES",
    "STATE_DIM",
    "ACTION_DIM",
    "STATE_LAYOUT",
    "ACTION_LAYOUT",
    "build_state_v2",
    "build_action_features_v2",
]
