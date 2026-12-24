from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import random


# ------------------------------
# 基础牌面与工具
# ------------------------------

RANK_ORDER: List[str] = [
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "J",
    "Q",
    "K",
    "A",
    "2",
    "BJ",
    "RJ",
]

# 与前端保持一致的数值大小：3~14(A)，2=15，小王=16，大王=17
RANK_TO_VALUE: Dict[str, int] = {
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
    "2": 15,
    "BJ": 16,
    "RJ": 17,
}


class HandType(Enum):
    """斗地主牌型枚举，名称与前端 `rules.ts` 对齐。"""

    INVALID = 0
    PASS_MOVE = auto()
    SINGLE = auto()
    PAIR = auto()
    TRIPLE = auto()
    TRIPLE_WITH_ONE = auto()
    TRIPLE_WITH_PAIR = auto()
    STRAIGHT = auto()
    DOUBLE_STRAIGHT = auto()
    TRIPLE_STRAIGHT = auto()
    BOMB = auto()
    ROCKET = auto()


@dataclass
class Move:
    cards: List[str]
    hand_type: HandType
    is_pass: bool = False
    meta: Dict[str, object] = field(default_factory=dict)


Role = Literal["landlord", "farmer"]


@dataclass
class PlayerState:
    hand_cards: List[str]
    role: Role


@dataclass
class GameState:
    """两副牌四人斗地主的最小可用规则状态。"""

    players: List[PlayerState]
    current_player: int
    landlord_id: int
    last_move: Optional[Move] = None
    last_move_player: Optional[int] = None
    consecutive_passes: int = 0
    history: List[Tuple[int, Move]] = field(default_factory=list)
    bottom_cards: List[str] = field(default_factory=list)


# ------------------------------
# 牌型识别
# ------------------------------

def _sorted_cards(cards: Sequence[str]) -> List[str]:
    return sorted(cards, key=lambda c: RANK_TO_VALUE[c])


def _count_ranks(cards: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for c in cards:
        counts[c] = counts.get(c, 0) + 1
    return counts


def _is_consecutive(ranks: List[str]) -> bool:
    """判断是否为不含 2 和王的连续点数。"""
    if not ranks:
        return False
    # 不允许包含 2 和王
    if any(r in {"2", "BJ", "RJ"} for r in ranks):
        return False
    values = [RANK_TO_VALUE[r] for r in ranks]
    return all(values[i + 1] - values[i] == 1 for i in range(len(values) - 1))


def getHandType(cards: Sequence[str]) -> Optional[HandType]:
    """仅返回牌型枚举，出错时返回 None。"""
    ht, _ = getHandTypeWithMeta(cards)
    return ht


def getHandTypeWithMeta(cards: Sequence[str]) -> Tuple[Optional[HandType], Dict[str, object]]:
    """
    识别给定牌列表的牌型及元信息。

    - cards: 仅包含点数字符串，如 ["3", "3", "4"]。
    """
    cards = list(cards)
    n = len(cards)
    meta: Dict[str, object] = {}

    if n == 0:
        return None, meta

    counts = _count_ranks(cards)
    unique_ranks = list(counts.keys())
    unique_ranks_sorted = _sorted_cards(unique_ranks)

    # Rocket：4 张王（两副牌的 4 张 Joker）
    joker_count = counts.get("BJ", 0) + counts.get("RJ", 0)
    if n == 4 and joker_count == 4:
        meta["type"] = HandType.ROCKET
        meta["power"] = 999
        return HandType.ROCKET, meta

    # 纯同点数牌：单 / 对 / 三 / 炸弹
    if len(unique_ranks) == 1:
        rank = unique_ranks[0]
        value = RANK_TO_VALUE[rank]
        meta["rank"] = rank
        if n == 1:
            meta["power"] = value
            return HandType.SINGLE, meta
        if n == 2:
            if counts[rank] == 2:
                meta["power"] = value
                return HandType.PAIR, meta
        if n == 3:
            if counts[rank] == 3:
                meta["power"] = value
                return HandType.TRIPLE, meta
        if counts[rank] >= 4:
            # Bomb power: rank_value + count * 100
            meta["length"] = counts[rank]
            meta["power"] = value + counts[rank] * 100
            return HandType.BOMB, meta

    # 三带一 / 三带二（TripleWithOne / TripleWithPair）
    if n == 4 or n == 5:
        triple_rank = None
        for r, c in counts.items():
            if c == 3:
                triple_rank = r
                break
        if triple_rank is not None:
            triple_value = RANK_TO_VALUE[triple_rank]
            if n == 4:
                # 三带一
                meta["triple_rank"] = triple_rank
                meta["power"] = triple_value
                return HandType.TRIPLE_WITH_ONE, meta
            if n == 5:
                # 三带二：剩余为一对
                for r, c in counts.items():
                    if r != triple_rank and c == 2:
                        meta["triple_rank"] = triple_rank
                        meta["pair_rank"] = r
                        meta["power"] = triple_value
                        return HandType.TRIPLE_WITH_PAIR, meta

    # 顺子：5 张及以上连续单牌（不含 2 / 王）
    if n >= 5 and all(c == 1 for c in counts.values()):
        # 前端：长度 n，所有点数各 1 张，连续，且最高牌 < 15（即不能包含 2/王）
        values_sorted = sorted(RANK_TO_VALUE[r] for r in unique_ranks_sorted)
        is_straight = True
        for i in range(len(values_sorted) - 1):
            if values_sorted[i + 1] - values_sorted[i] != 1 or values_sorted[i + 1] >= 15:
                is_straight = False
                break
        if is_straight and len(unique_ranks_sorted) == n:
            start_rank = unique_ranks_sorted[0]
            meta["start_rank"] = start_rank
            meta["length"] = n
            meta["power"] = RANK_TO_VALUE[start_rank]
            return HandType.STRAIGHT, meta

    # 连对：3 对及以上连续对子（不含 2 / 王）
    if n >= 6 and n % 2 == 0 and all(c == 2 for c in counts.values()):
        if len(unique_ranks_sorted) == n // 2 and _is_consecutive(unique_ranks_sorted):
            start_rank = unique_ranks_sorted[0]
            meta["start_rank"] = start_rank
            meta["length"] = len(unique_ranks_sorted)
            meta["power"] = RANK_TO_VALUE[start_rank]
            return HandType.DOUBLE_STRAIGHT, meta

    # 飞机（三顺）：2 组及以上连续三张（不含 2 / 王）
    if n >= 6 and n % 3 == 0 and all(c == 3 for c in counts.values()):
        if len(unique_ranks_sorted) == n // 3 and _is_consecutive(unique_ranks_sorted):
            start_rank = unique_ranks_sorted[0]
            meta["start_rank"] = start_rank
            meta["length"] = len(unique_ranks_sorted)
            meta["power"] = RANK_TO_VALUE[start_rank]
            return HandType.TRIPLE_STRAIGHT, meta

    return None, meta


# ------------------------------
# 出牌比较与合法性判断
# ------------------------------

def canPlay(candidate_cards: Sequence[str], last_move: Optional[Move]) -> bool:
    """
    判断 candidate 是否可以在 last_move 之后出。
    - last_move 为 None 或 PASS 时，任何合法牌型都可以出。
    - 否则必须满足：
      - 同牌型且长度要求一致；
      - 或 candidate 为炸弹且 last_move 非炸弹；
      - 或 candidate 为火箭（双王）。
    """
    ht_cand, meta_cand = getHandTypeWithMeta(candidate_cards)
    if ht_cand is None or ht_cand == HandType.INVALID:
        return False

    if last_move is None or last_move.is_pass or last_move.hand_type == HandType.PASS_MOVE:
        return True

    ht_last = last_move.hand_type
    meta_last = last_move.meta or {}

    # Rockets beat everything
    if ht_cand == HandType.ROCKET:
        return True

    if ht_last == HandType.ROCKET:
        return False

    # Bombs beat non-bombs
    if ht_cand == HandType.BOMB and ht_last != HandType.BOMB:
        return True

    # 其他情况：牌型必须一致
    if ht_cand != ht_last:
        return False

    # 同类型比较 power；非炸弹要求长度相同
    power_cand = int(meta_cand.get("power", 0))
    power_last = int(meta_last.get("power", 0))

    if ht_cand == HandType.BOMB:
        return power_cand > power_last

    if len(candidate_cards) != len(last_move.cards):
        return False

    return power_cand > power_last


# ------------------------------
# 合法出牌枚举（基于手牌 + 上家牌）
# ------------------------------

# 预计算点数索引，加速合法出牌定向枚举
_RANK_INDEX: Dict[str, int] = {r: i for i, r in enumerate(RANK_ORDER)}
_RANK_VALUES: List[int] = [RANK_TO_VALUE[r] for r in RANK_ORDER]
_PASS_MOVE_TEMPLATE = Move(cards=[], hand_type=HandType.PASS_MOVE, is_pass=True)


def _count_list(cards: Sequence[str]) -> List[int]:
    cnt = [0] * 15
    ri = _RANK_INDEX
    for c in cards:
        cnt[ri[c]] += 1
    return cnt


def _append_runs(
    moves: List[Move],
    cnt: List[int],
    min_count: int,
    min_len: int,
    exact_len: Optional[int],
    min_start_val: int,
    hand_type: HandType,
) -> None:
    """在 3..A（索引 0..11）上直接枚举满足张数、长度和起点大小下限的连续牌型。"""
    ranks = RANK_ORDER
    vals = _RANK_VALUES
    i = 0
    while i < 12:
        if cnt[i] < min_count:
            i += 1
            continue
        j = i
        while j < 12 and cnt[j] >= min_count:
            j += 1
        # [i, j) 为一段连续可用点数
        if exact_len is None:
            for s in range(i, j - min_len + 1):
                sv = vals[s]
                if sv <= min_start_val:
                    continue
                for e in range(s + min_len, j + 1):
                    if min_count == 1:
                        cards = ranks[s:e]
                    else:
                        cards = [ranks[k] for k in range(s, e) for _ in range(min_count)]
                    moves.append(
                        Move(
                            cards=cards,
                            hand_type=hand_type,
                            meta={
                                "start_rank": ranks[s],
                                "length": e - s,
                                "power": sv,
                            },
                        )
                    )
        else:
            if j - i >= exact_len:
                for s in range(i, j - exact_len + 1):
                    sv = vals[s]
                    if sv <= min_start_val:
                        continue
                    e = s + exact_len
                    if min_count == 1:
                        cards = ranks[s:e]
                    else:
                        cards = [ranks[k] for k in range(s, e) for _ in range(min_count)]
                    moves.append(
                        Move(
                            cards=cards,
                            hand_type=hand_type,
                            meta={
                                "start_rank": ranks[s],
                                "length": exact_len,
                                "power": sv,
                            },
                        )
                    )
        i = j


def _enumerate_all_basic_moves(hand_cards: Sequence[str]) -> List[Move]:
    """生成在“无上家限制”时的全部基础出牌（不含 PASS，顺序天然去重）。

    覆盖：单张、对子、三张、炸弹(4..c张)、Rocket(4张王)、三带一、三带二、顺子、连对、飞机。
    """
    cnt = _count_list(hand_cards)
    ranks = RANK_ORDER
    vals = _RANK_VALUES
    moves: List[Move] = []

    present: List[int] = []
    pairs: List[int] = []
    triples: List[int] = []

    for i in range(15):
        c = cnt[i]
        if c == 0:
            continue
        r = ranks[i]
        v = vals[i]
        present.append(i)
        moves.append(Move(cards=[r], hand_type=HandType.SINGLE, meta={"rank": r, "power": v}))
        if c >= 2:
            pairs.append(i)
            moves.append(Move(cards=[r, r], hand_type=HandType.PAIR, meta={"rank": r, "power": v}))
        if c >= 3:
            triples.append(i)
            moves.append(Move(cards=[r, r, r], hand_type=HandType.TRIPLE, meta={"rank": r, "power": v}))
        if c >= 4:
            for k in range(4, c + 1):
                moves.append(
                    Move(
                        cards=[r] * k,
                        hand_type=HandType.BOMB,
                        meta={"rank": r, "length": k, "power": v + k * 100},
                    )
                )

    # Rocket：4 张王（索引 13=BJ, 14=RJ）
    if cnt[13] + cnt[14] == 4:
        moves.append(Move(cards=["BJ", "BJ", "RJ", "RJ"], hand_type=HandType.ROCKET, meta={"power": 999}))

    # 三带一 / 三带二
    for ti in triples:
        tr = ranks[ti]
        tv = vals[ti]
        t_cards = [tr, tr, tr]
        for si in present:
            if si == ti:
                continue
            moves.append(
                Move(
                    cards=t_cards + [ranks[si]],
                    hand_type=HandType.TRIPLE_WITH_ONE,
                    meta={"triple_rank": tr, "power": tv},
                )
            )
        for pi in pairs:
            if pi == ti:
                continue
            pr = ranks[pi]
            moves.append(
                Move(
                    cards=t_cards + [pr, pr],
                    hand_type=HandType.TRIPLE_WITH_PAIR,
                    meta={"triple_rank": tr, "pair_rank": pr, "power": tv},
                )
            )

    # 顺子 / 连对 / 飞机
    _append_runs(moves, cnt, 1, 5, None, -1, HandType.STRAIGHT)
    _append_runs(moves, cnt, 2, 3, None, -1, HandType.DOUBLE_STRAIGHT)
    _append_runs(moves, cnt, 3, 2, None, -1, HandType.TRIPLE_STRAIGHT)
    return moves


def generateAllLegalMoves_from_hand(hand_cards: Sequence[str], last_move: Optional[Move]) -> List[Move]:
    """
    基于「手牌 + 上家出牌」按上家牌型定向枚举所有合法出牌。
    """
    if last_move is None or last_move.is_pass or last_move.hand_type == HandType.PASS_MOVE:
        moves = _enumerate_all_basic_moves(hand_cards)
        return moves if moves else [_PASS_MOVE_TEMPLATE]

    ht_last = last_move.hand_type
    if ht_last == HandType.ROCKET:
        return [_PASS_MOVE_TEMPLATE]

    meta_last = last_move.meta
    if meta_last and "power" in meta_last:
        last_power = int(meta_last["power"])
    else:
        ht_calc, meta_calc = getHandTypeWithMeta(last_move.cards)
        if ht_calc is None:
            moves = _enumerate_all_basic_moves(hand_cards)
            return moves if moves else [_PASS_MOVE_TEMPLATE]
        ht_last = ht_calc
        last_power = int(meta_calc.get("power", 0))
        if ht_last == HandType.ROCKET:
            return [_PASS_MOVE_TEMPLATE]

    cnt = _count_list(hand_cards)
    ranks = RANK_ORDER
    vals = _RANK_VALUES
    last_len = len(last_move.cards)
    moves: List[Move] = []

    # 1. 同牌型压制（炸弹在步骤 2 统一处理）
    if ht_last == HandType.SINGLE:
        for i in range(15):
            if cnt[i] >= 1 and vals[i] > last_power:
                r = ranks[i]
                moves.append(Move(cards=[r], hand_type=HandType.SINGLE, meta={"rank": r, "power": vals[i]}))
    elif ht_last == HandType.PAIR:
        for i in range(15):
            if cnt[i] >= 2 and vals[i] > last_power:
                r = ranks[i]
                moves.append(Move(cards=[r, r], hand_type=HandType.PAIR, meta={"rank": r, "power": vals[i]}))
    elif ht_last == HandType.TRIPLE:
        for i in range(15):
            if cnt[i] >= 3 and vals[i] > last_power:
                r = ranks[i]
                moves.append(Move(cards=[r, r, r], hand_type=HandType.TRIPLE, meta={"rank": r, "power": vals[i]}))
    elif ht_last == HandType.TRIPLE_WITH_ONE and last_len == 4:
        for ti in range(15):
            if cnt[ti] >= 3 and vals[ti] > last_power:
                tr = ranks[ti]
                tv = vals[ti]
                t_cards = [tr, tr, tr]
                for si in range(15):
                    if si != ti and cnt[si] >= 1:
                        moves.append(
                            Move(
                                cards=t_cards + [ranks[si]],
                                hand_type=HandType.TRIPLE_WITH_ONE,
                                meta={"triple_rank": tr, "power": tv},
                            )
                        )
    elif ht_last == HandType.TRIPLE_WITH_PAIR and last_len == 5:
        for ti in range(15):
            if cnt[ti] >= 3 and vals[ti] > last_power:
                tr = ranks[ti]
                tv = vals[ti]
                t_cards = [tr, tr, tr]
                for pi in range(15):
                    if pi != ti and cnt[pi] >= 2:
                        pr = ranks[pi]
                        moves.append(
                            Move(
                                cards=t_cards + [pr, pr],
                                hand_type=HandType.TRIPLE_WITH_PAIR,
                                meta={"triple_rank": tr, "pair_rank": pr, "power": tv},
                            )
                        )
    elif ht_last == HandType.STRAIGHT and last_len >= 5:
        _append_runs(moves, cnt, 1, 5, last_len, last_power, HandType.STRAIGHT)
    elif ht_last == HandType.DOUBLE_STRAIGHT and last_len >= 6 and last_len % 2 == 0:
        _append_runs(moves, cnt, 2, 3, last_len // 2, last_power, HandType.DOUBLE_STRAIGHT)
    elif ht_last == HandType.TRIPLE_STRAIGHT and last_len >= 6 and last_len % 3 == 0:
        _append_runs(moves, cnt, 3, 2, last_len // 3, last_power, HandType.TRIPLE_STRAIGHT)

    # 2. 炸弹压制
    is_last_bomb = ht_last == HandType.BOMB
    for i in range(15):
        c = cnt[i]
        if c < 4:
            continue
        r = ranks[i]
        v = vals[i]
        for k in range(4, c + 1):
            p = v + k * 100
            if not is_last_bomb or p > last_power:
                moves.append(
                    Move(
                        cards=[r] * k,
                        hand_type=HandType.BOMB,
                        meta={"rank": r, "length": k, "power": p},
                    )
                )

    # 3. 火箭压制
    if cnt[13] + cnt[14] == 4:
        moves.append(Move(cards=["BJ", "BJ", "RJ", "RJ"], hand_type=HandType.ROCKET, meta={"power": 999}))

    # 4. PASS
    moves.append(_PASS_MOVE_TEMPLATE)
    return moves


# 为保持向后兼容，对外暴露旧的函数名
def generateAllLegalMoves(hand_cards: Sequence[str], last_move: Optional[Move]) -> List[Move]:
    return generateAllLegalMoves_from_hand(hand_cards, last_move)


# ------------------------------
# 完整对局状态相关接口（供环境使用）
# ------------------------------

def _build_full_deck() -> List[str]:
    """构造两副牌的点数列表（不区分花色）。"""
    deck: List[str] = []
    for _ in range(2):  # 两副牌
        for r in RANK_ORDER[:-2]:  # 普通牌 52 张/副（不含王）
            # 一副牌中该点数有 4 张
            deck.extend([r] * 4)
        # 小王 + 大王
        deck.append("BJ")
        deck.append("RJ")
    return deck


def dealInitialHands(seed: Optional[int] = None) -> GameState:
    """
    生成两副牌四人局的初始状态（带 8 张底牌）。

    - 108 张牌：每人先发 25 张，留 8 张底牌给地主（地主 33 张，农民各 25 张）。
    - 随机选择地主，其余为农民。
    """
    rng = random.Random(seed)
    deck = _build_full_deck()
    rng.shuffle(deck)

    bottom_size = 8
    base_hand_size = (len(deck) - bottom_size) // 4  # 25
    bottom_cards = sorted(deck[-bottom_size:], key=lambda c: RANK_TO_VALUE[c])

    players: List[PlayerState] = []
    landlord_id = rng.randint(0, 3)
    for i in range(4):
        cards = list(deck[i * base_hand_size : (i + 1) * base_hand_size])
        role: Role = "landlord" if i == landlord_id else "farmer"
        if i == landlord_id:
            cards.extend(bottom_cards)
        hand = sorted(cards, key=lambda c: RANK_TO_VALUE[c])
        players.append(PlayerState(hand_cards=hand, role=role))

    state = GameState(
        players=players,
        current_player=landlord_id,
        landlord_id=landlord_id,
        last_move=None,
        last_move_player=None,
        consecutive_passes=0,
        history=[],
        bottom_cards=bottom_cards,
    )
    return state


def generateAllLegalMoves_from_state(state: GameState) -> List[Move]:
    """基于完整游戏状态生成当前玩家的全部合法出牌。"""
    player = state.players[state.current_player]
    return generateAllLegalMoves_from_hand(player.hand_cards, state.last_move)


def applyMove(state: GameState, move: Move) -> GameState:
    """
    在给定状态上应用一次出牌，返回新的状态对象（不就地修改原对象）。
    - 更新当前玩家手牌；
    - 维护 last_move / last_move_player / consecutive_passes；
    - 轮转 current_player。
    """
    # 深拷贝必要字段
    new_players: List[PlayerState] = []
    for p in state.players:
        new_players.append(PlayerState(hand_cards=list(p.hand_cards), role=p.role))

    cur = state.current_player
    player = new_players[cur]

    new_history = list(state.history)

    if not move.is_pass and move.cards:
        # 从手牌中移除这些牌（按点数移除）
        hand_counts = _count_ranks(player.hand_cards)
        move_counts = _count_ranks(move.cards)
        for r, c in move_counts.items():
            if hand_counts.get(r, 0) < c:
                raise ValueError(f"player {cur} does not have enough cards of rank {r}")
        # 实际删除
        for r, c in move_counts.items():
            for _ in range(c):
                player.hand_cards.remove(r)

        last_move = move
        last_move_player = cur
        consecutive_passes = 0
    else:
        # PASS
        last_move = state.last_move
        last_move_player = state.last_move_player
        consecutive_passes = state.consecutive_passes
        if last_move is not None and not last_move.is_pass:
            consecutive_passes += 1
            if consecutive_passes >= 3:
                # 一轮结束，清空 last_move
                last_move = None
                last_move_player = None
                consecutive_passes = 0

    new_history.append((cur, move))

    next_player = (cur + 1) % 4

    return GameState(
        players=new_players,
        current_player=next_player,
        landlord_id=state.landlord_id,
        last_move=last_move,
        last_move_player=last_move_player,
        consecutive_passes=consecutive_passes,
        history=new_history,
        bottom_cards=list(state.bottom_cards),
    )


def isTerminal(state: GameState) -> bool:
    """任一玩家手牌出完则终局。"""
    return any(len(p.hand_cards) == 0 for p in state.players)


def getWinner(state: GameState) -> Optional[str]:
    """
    返回 "landlord" / "farmers" / None。
    - 若未终局：返回 None；
    - 若终局：若地主玩家出完牌则地主胜，否则农民胜。
    """
    winner_player = None
    for idx, p in enumerate(state.players):
        if len(p.hand_cards) == 0:
            winner_player = idx
            break
    if winner_player is None:
        return None
    if winner_player == state.landlord_id:
        return "landlord"
    return "farmers"


def extractHandCards(state: GameState, player_id: int) -> List[str]:
    """从状态中提取指定玩家手牌的拷贝。"""
    return list(state.players[player_id].hand_cards)


def getLastMove(state: GameState) -> Optional[Move]:
    """获取当前轮的上家出牌对象。"""
    return state.last_move


__all__ = [
    "HandType",
    "Move",
    "Role",
    "PlayerState",
    "GameState",
    "getHandType",
    "getHandTypeWithMeta",
    "canPlay",
    "generateAllLegalMoves",
    "generateAllLegalMoves_from_hand",
    "generateAllLegalMoves_from_state",
    "dealInitialHands",
    "applyMove",
    "isTerminal",
    "getWinner",
    "extractHandCards",
    "getLastMove",
]

