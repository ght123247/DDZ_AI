# 斗地主游戏规则引擎

## 概述

`rules/engine.py` 实现了完整的4人两副牌斗地主游戏规则引擎。

## 功能特性

### 1. 牌型识别 (`getHandType` / `getHandTypeWithMeta`)

支持以下所有牌型：

- **单牌** (SINGLE): 1张牌
- **对子** (PAIR): 2张相同点数
- **三张** (TRIPLE): 3张相同点数
- **炸弹** (BOMB): 4张及以上相同点数
- **火箭** (BOMB + is_rocket=True): 双王（BJ + RJ）
- **三带一** (TRIPLE_WITH_SINGLE): 三张 + 一张单牌
- **三带二** (TRIPLE_WITH_PAIR): 三张 + 一对
- **四带二** (FOUR_WITH_TWOSINGLES): 四张 + 两张单牌或两对
- **顺子** (STRAIGHT): 5张及以上连续单牌（不包含2和王）
- **双顺/连对** (DOUBLE_SEQUENCE): 3对及以上连续对子
- **三顺/飞机** (TRIPLE_SEQUENCE): 2组及以上连续三张
- **飞机带翅膀**: 三顺带单或带对

### 2. 出牌合法性判断 (`canPlay`)

判断当前选择的牌是否可以压过上家：

- 如果上家没有出牌，任何合法牌型都可以出
- 炸弹可以压非炸弹
- 火箭可以压所有牌（包括炸弹）
- 同类型牌型比较大小
- 顺子/双顺/三顺需要相同长度才能比较

### 3. 生成所有合法出牌 (`generateAllLegalMoves`)

穷举当前手牌下的所有合法出牌：

- 无上家时：生成所有可能的牌型组合
- 有上家时：只生成能压过上家的牌型
- 自动包含PASS选项（如果有上家）
- 自动去重，避免重复的Move

## 牌面大小顺序

```
3 < 4 < 5 < 6 < 7 < 8 < 9 < 10 < J < Q < K < A < 2 < BJ < RJ
```

## 使用示例

```python
from rules.engine import getHandType, canPlay, generateAllLegalMoves
from data.game_state import Move, HandType

# 识别牌型
hand_type = getHandType(["3", "3", "3", "4"])  # 返回 HandType.TRIPLE_WITH_SINGLE

# 判断是否可以出牌
last_move = Move(cards=["3"], hand_type=HandType.SINGLE, meta={"rank": "3"})
can_play = canPlay(["4"], last_move)  # 返回 True

# 生成所有合法出牌
hand = ["3", "3", "4", "4", "5", "5", "6", "7", "8", "9", "10"]
legal_moves = generateAllLegalMoves(hand, None)  # 返回所有可能的出牌
```

## 注意事项

1. **牌面表示**: 使用字符串表示牌面，如 "3", "J", "BJ", "RJ"
2. **元信息**: Move对象包含meta字段，存储牌型的额外信息（如顺子起点、炸弹张数等）
3. **性能**: `generateAllLegalMoves` 会穷举所有可能，对于手牌较多的情况可能较慢
4. **两副牌**: 支持两副牌（108张），每张点数最多8张（普通牌）或2张（王）

## 测试

运行测试脚本验证规则引擎：

```bash
python test_rules.py
```
