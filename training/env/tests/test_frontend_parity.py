"""
前端规则一致性测试（差分测试）。

以项目根目录的 `rules.ts`（前端真实规则）为 oracle，通过 Node 直接执行，
与 Python 规则引擎 `rules/engine.py` 对比：

1. 牌型识别：对大量牌组（小规模穷举 + 随机结构化样本）比较 牌型 / power。
2. 合法出牌集合：对随机「手牌 + 上家牌」，用 oracle 暴力枚举手牌的所有子集并用前端
   canPlay 过滤，得到“前端认为合法的出牌集合”，与 Python `generateAllLegalMoves` 比较。

需要 Node >= 22.7（使用 --experimental-transform-types 直接执行 .ts）。
没有 node 时整体跳过。
"""
from __future__ import annotations

import itertools
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from rules.engine import (
    RANK_ORDER,
    RANK_TO_VALUE,
    HandType,
    Move,
    generateAllLegalMoves,
    getHandTypeWithMeta,
)

ORACLE_DIR = Path(__file__).resolve().parent / "ts_oracle"
RULES_TS = Path(__file__).resolve().parents[3] / "rules.ts"

MAX_COPIES = {r: (2 if r in ("BJ", "RJ") else 8) for r in RANK_ORDER}

TS_TO_PY = {
    "Single": HandType.SINGLE,
    "Pair": HandType.PAIR,
    "Triple": HandType.TRIPLE,
    "TripleWithOne": HandType.TRIPLE_WITH_ONE,
    "TripleWithPair": HandType.TRIPLE_WITH_PAIR,
    "Straight": HandType.STRAIGHT,
    "DoubleStraight": HandType.DOUBLE_STRAIGHT,
    "TripleStraight": HandType.TRIPLE_STRAIGHT,
    "Bomb": HandType.BOMB,
    "Rocket": HandType.ROCKET,
}

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not RULES_TS.exists(),
    reason="需要 node 和根目录 rules.ts",
)


def canon(cards: List[str]) -> str:
    return ",".join(sorted(cards, key=lambda c: RANK_TO_VALUE[c]))


def run_oracle(payload: dict) -> dict:
    with tempfile.TemporaryDirectory() as td:
        inp, out = Path(td) / "in.json", Path(td) / "out.json"
        inp.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            ["node", "--experimental-transform-types", "--no-warnings",
             str(ORACLE_DIR / "run_oracle.mjs"), str(inp), str(out)],
            capture_output=True, text=True, timeout=600,
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(out.read_text(encoding="utf-8"))


def _multisets(max_size: int):
    """穷举所有大小 1..max_size 的牌多重集（受两副牌张数上限约束）。"""
    for size in range(1, max_size + 1):
        for combo in itertools.combinations_with_replacement(RANK_ORDER, size):
            ok = True
            for r in set(combo):
                if combo.count(r) > MAX_COPIES[r]:
                    ok = False
                    break
            if ok:
                yield list(combo)


def _structured_samples(rng: random.Random, n: int) -> List[List[str]]:
    normal = RANK_ORDER[:13]
    out: List[List[str]] = []
    for _ in range(n):
        kind = rng.choice(["straight", "dstraight", "tstraight", "triple_x", "bomb", "rand", "airplane_wings"])
        if kind == "straight":
            L = rng.randint(3, 12)
            s = rng.randint(0, 13 - L)
            cards = normal[s:s + L]
            if rng.random() < 0.3:
                cards = cards + [rng.choice(RANK_ORDER)]
        elif kind == "dstraight":
            L = rng.randint(2, 6)
            s = rng.randint(0, 13 - L)
            cards = [r for r in normal[s:s + L] for _ in range(2)]
        elif kind == "tstraight":
            L = rng.randint(2, 4)
            s = rng.randint(0, 13 - L)
            cards = [r for r in normal[s:s + L] for _ in range(3)]
        elif kind == "airplane_wings":
            L = rng.randint(2, 3)
            s = rng.randint(0, 13 - L)
            cards = [r for r in normal[s:s + L] for _ in range(3)]
            cards += [rng.choice(RANK_ORDER) for _ in range(L * rng.randint(1, 2))]
        elif kind == "triple_x":
            t = rng.choice(RANK_ORDER[:13])
            cards = [t] * 3 + [rng.choice(RANK_ORDER) for _ in range(rng.randint(0, 3))]
        elif kind == "bomb":
            r = rng.choice(RANK_ORDER[:13])
            cards = [r] * rng.randint(4, 8)
            if rng.random() < 0.3:
                cards.append(rng.choice(RANK_ORDER))
        else:
            cards = [rng.choice(RANK_ORDER) for _ in range(rng.randint(1, 12))]
        # 裁剪到张数上限
        cnt: Dict[str, int] = {}
        valid: List[str] = []
        for c in cards:
            if cnt.get(c, 0) < MAX_COPIES[c]:
                cnt[c] = cnt.get(c, 0) + 1
                valid.append(c)
        if valid:
            rng.shuffle(valid)
            out.append(valid)
    return out


def test_hand_type_parity() -> None:
    rng = random.Random(2026)
    cases = list(_multisets(5)) + _structured_samples(rng, 4000)
    # 四张王（火箭）
    cases.append(["BJ", "BJ", "RJ", "RJ"])
    res = run_oracle({"type_cases": cases})["types"]
    mismatches = []
    for cards, ts in zip(cases, res):
        ht, meta = getHandTypeWithMeta(cards)
        ts_type = TS_TO_PY.get(ts["type"])  # Invalid -> None
        if ht != ts_type:
            mismatches.append((canon(cards), ht.name if ht else None, ts["type"]))
            continue
        if ht is not None and int(meta.get("power", 0)) != int(ts["power"]):
            mismatches.append((canon(cards), f"power={meta.get('power')}", f"power={ts['power']}"))
    assert not mismatches, f"{len(mismatches)} 个牌型不一致，前 15 个: {mismatches[:15]}"


def _random_hand(rng: random.Random) -> List[str]:
    """偏结构化的小手牌（<=12 张），保证存在对子/三张/顺子/炸弹等可比较结构。"""
    mode = rng.choice(["run", "dups", "mix"])
    hand: List[str] = []
    if mode in ("run", "mix"):
        L = rng.randint(5, 8)
        s = rng.randint(0, 13 - L)
        hand += RANK_ORDER[s:s + L]
    if mode in ("dups", "mix"):
        for _ in range(rng.randint(1, 3)):
            r = rng.choice(RANK_ORDER)
            hand += [r] * rng.randint(2, 5)
    hand += [rng.choice(RANK_ORDER) for _ in range(rng.randint(0, 3))]
    cnt: Dict[str, int] = {}
    out: List[str] = []
    for c in hand:
        if cnt.get(c, 0) < MAX_COPIES[c]:
            cnt[c] = cnt.get(c, 0) + 1
            out.append(c)
    return out[:12]


def _as_move(cards: List[str]) -> Optional[Move]:
    ht, meta = getHandTypeWithMeta(cards)
    if ht is None:
        return None
    return Move(cards=list(cards), hand_type=ht, meta=meta)


def test_legal_moves_parity() -> None:
    rng = random.Random(7)
    cases = []
    last_moves: List[Optional[Move]] = []
    for i in range(600):
        hand = _random_hand(rng)
        last_cards: Optional[List[str]] = None
        if i % 4 != 0:  # 25% 为领出
            other = _random_hand(rng)
            cands = [m for m in generateAllLegalMoves(other, None) if not m.is_pass]
            if cands:
                last_cards = rng.choice(cands).cards
        last_moves.append(_as_move(last_cards) if last_cards else None)
        cases.append({"hand": hand, "last": last_cards})
    # 火箭、多张炸弹、连对、飞机相关强制样例
    forced = [
        (["BJ", "BJ", "RJ", "RJ", "3", "3", "3", "3", "3"], None),
        (["BJ", "BJ", "RJ", "RJ", "3", "3", "3", "3", "3"], ["3"]),
        (["BJ", "BJ", "RJ", "RJ", "3", "3", "3", "3", "3"], ["A", "A"]),
        (["BJ", "BJ", "RJ", "RJ", "3", "3", "3", "3", "3"], ["9", "9", "9", "9"]),
        (["4", "4", "5", "5", "6", "6", "7", "7", "9", "9", "9", "9"], ["3", "3", "4", "4", "5", "5"]),
        (["5", "5", "6", "6", "7", "7", "8", "8", "K", "K", "K", "K"], ["6", "6", "7", "7", "8", "8"]),
        (["6", "6", "6", "7", "7", "7", "8", "8", "8", "3", "3", "3"], ["3", "3", "3", "4", "4", "4"]),
        (["3", "3", "3", "3", "3", "4", "4", "4", "4", "4", "5", "5"], ["4", "4", "4", "4"]),
        (["3", "3", "3", "3", "3", "3", "7", "7", "7", "7", "7", "7"], ["6", "6", "6", "6", "6", "6"]),
        (["2", "2", "2", "2", "2", "2", "2", "2"], ["BJ", "BJ", "RJ", "RJ"]),
        (["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"], ["5", "6", "7", "8", "9"]),
        (["5", "5", "5", "5", "8", "8", "8", "8", "9", "9", "J", "K"], ["4", "4", "4", "6", "6"]),
        (["5", "5", "5", "5", "8", "8", "8", "8", "9", "9", "J", "K"], ["4", "4", "4", "6"]),
    ]
    for hand, last in forced:
        cases.append({"hand": hand, "last": last})
        last_moves.append(_as_move(last) if last else None)

    ts_legal = run_oracle({"legal_cases": cases})["legal"]
    bad = []
    for case, last_move, expected in zip(cases, last_moves, ts_legal):
        py = {canon(m.cards) for m in generateAllLegalMoves(case["hand"], last_move) if not m.is_pass}
        exp = set(expected)
        if py != exp:
            bad.append({
                "hand": canon(case["hand"]),
                "last": canon(case["last"]) if case["last"] else None,
                "only_py": sorted(py - exp)[:5],
                "only_ts": sorted(exp - py)[:5],
            })
    assert not bad, f"{len(bad)}/{len(cases)} 个局面合法出牌集合不一致，前 5 个: {bad[:5]}"
