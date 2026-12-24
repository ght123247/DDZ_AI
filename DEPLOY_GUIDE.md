# 跨设备部署与前端对接指南（4 人两副牌斗地主 AI）

本仓库已包含**可直接部署的全部 ONNX 模型、规则源码、机器可读规格与黄金校验向量**。在任何设备（Web / Node.js / Python / 桌面端）拉取仓库即可对接。

---

## 1. 交付产物清单（`training/export/`）

| 文件 | 用途 | 输入 | 输出 |
|---|---|---|---|
| `ddz_landlord.onnx` | 地主出牌评分模型（`role_idx = 0`） | `state: float32[1, 397]`, `actions: float32[A, 53]` | `scores: float32[A]` |
| `ddz_farmer_down.onnx` | 地主下家农民评分模型（`role_idx = 1`） | 同上 | 同上 |
| `ddz_farmer_mid.onnx` | 地主对家农民评分模型（`role_idx = 2`） | 同上 | 同上 |
| `ddz_farmer_up.onnx` | 地主上家/顶牌位农民评分模型（`role_idx = 3`） | 同上 | 同上 |
| `ddz_bidder.onnx` | 叫地主胜率评估模型（拿底牌前 25 张） | `hand_feat: float32[B, 80]` | `win_prob: float32[B]` |
| `model_spec.json` | 机器可读的维度、切片、牌面/牌型顺序、角色路由 | - | JSON |
| `golden_vectors.json` | 5 个真实出牌局面 + 3 组叫地主黄金校验样本 | - | JSON |
| `champion.pt` / `bidder.pt` | PyTorch 权重（供后续继续训练使用） | - | `.pt` |

**同步规则文件**：
- TypeScript 前端规则：[rules.ts](./rules.ts)（已与 Python 引擎通过差分一致性测试 `training/env/tests/test_frontend_parity.py`）
- Python 权威规则：[rules/engine.py](./rules/engine.py)
- 编码 V3 参考实现：[training/env/encodings_v3.py](./training/env/encodings_v3.py)（复用 [encodings_v2.py](./training/env/encodings_v2.py)）
- 叫地主编码参考实现：[training/scripts/train_bidder.py](./training/scripts/train_bidder.py) (`encode_bid_hand`)

---

## 2. 核心规则约定（必须与前端完全一致）

1. **牌堆**：两副牌共 **108 张**，不区分花色，点数顺序：
   ```
   ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "BJ", "RJ"]
   ```
   对应数值：`3..14(A), 2=15, BJ(小王)=16, RJ(大王)=17`。  
   单点数最大张数 `MAX_COUNT`：`[8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 2, 2]`。
2. **发牌与底牌**：每人先发 **25 张**，留 **8 张公开底牌**归地主（开局地主 **33 张**，3 位农民各 **25 张**）。底牌对所有玩家公开，并写入状态向量 `bottom_cards`。
3. **支持牌型**（11 类，`HAND_TYPE_ORDER`）：
   ```
   0: PASS_MOVE        过牌
   1: SINGLE           单张
   2: PAIR             对子
   3: TRIPLE           三张
   4: TRIPLE_WITH_ONE  三带一
   5: TRIPLE_WITH_PAIR 三带二
   6: STRAIGHT         顺子（>=5 张连续单牌，不含 2/王）
   7: DOUBLE_STRAIGHT  连对（>=3 对连续对子，不含 2/王）
   8: TRIPLE_STRAIGHT  纯飞机（>=2 组连续三张，不含 2/王，不含翅膀）
   9: BOMB             炸弹（4~8 张同点数；允许从 >=5 张同点数中拆出任意 4..c 张；power = rank_val + len*100）
   10: ROCKET          四张王（BJ,BJ,RJ,RJ；power = 999，压制一切）
   ```
4. **轮次结算**：逆/顺时针座位编号 `0, 1, 2, 3`，出牌后 `next = (cur + 1) % 4`；连续 **3 人 PASS** 后清空 `last_move`，由最后一次有效出牌者新一轮领出。

---

## 3. 角色路由公式

每次需要 AI 出牌时，按**相对地主顺位**选择对应的 ONNX 模型：
```ts
const roleIdx = (currentPlayer - landlordId + 4) % 4;
// 0 -> ddz_landlord.onnx
// 1 -> ddz_farmer_down.onnx
// 2 -> ddz_farmer_mid.onnx
// 3 -> ddz_farmer_up.onnx
```

---

## 4. 特征编码规范

### 4.1 状态向量（V3，`397` 维 float32）
全部以**当前出牌人 `cur`** 为视角，相对座位 `rel = (seat - cur + 4) % 4`（`0=自己, 1=下家, 2=对家, 3=上家`）：

| 切片 `[start, stop)` | 字段 | 维度 | 说明 |
|---|---|---:|---|
| `[0, 15)` | `hand` | 15 | 自己手牌点数计数 / `MAX_COUNT` |
| `[15, 75)` | `hand_ge` | 60 | 4×15：`hand>=1, >=2, >=3, >=4` 的 0/1 指示 |
| `[75, 90)` | `unseen` | 15 | `max(MAX_COUNT - hand - played_total, 0) / MAX_COUNT` |
| `[90, 150)` | `played_rel` | 60 | 4×15：4 个相对座位各自已出牌 / `MAX_COUNT` |
| `[150, 165)` | `bottom_cards` | 15 | 公开 8 张底牌计数 / `MAX_COUNT` |
| `[165, 169)` | `cards_left_rel` | 4 | 4 个相对座位剩余牌数 / 33 |
| `[169, 173)` | `landlord_rel` | 4 | 地主相对座位 one-hot |
| `[173, 188)` | `last_counts` | 15 | 当前轮上一手有效出牌计数 / `MAX_COUNT`（领出全 0） |
| `[188, 199)` | `last_type` | 11 | 上一手牌型 one-hot（领出全 0） |
| `[199, 203)` | `last_player_rel` | 4 | 上一手出牌人相对座位 one-hot（领出全 0） |
| `[203, 204)` | `last_is_teammate` | 1 | 上一手有效出牌是否来自队友 |
| `[204, 205)` | `is_new_round` | 1 | `last_move` 为空或 PASS 时为 `1` |
| `[205, 206)` | `consecutive_passes` | 1 | 连续 PASS 次数 / 3 |
| `[206, 210)` | `bombs_played_rel` | 4 | `min(4 相对座位已出炸弹火箭数 / 4, 1)` |
| `[210, 211)` | `progress` | 1 | 已出总牌数 / 108 |
| `[211, 371)` | `history` | 160 | 最近 8 手（**最新在前**），每手 20 维：`[rel_onehot(4), counts/MAX_COUNT(15), is_pass(1)]` |
| `[371, 387)` | `cards_left_exact` | 16 | 4×4：各相对座位 `[==1, ==2, ==3, <=5]` |
| `[387, 393)` | `tactical_flags` | 6 | `[ll==1, ll==2, ll<=5, any_mate==1, any_mate==2, (cur+1)%4==ll]` |
| `[393, 397)` | `control_flags` | 4 | `[unseen有王, unseen_2/8, unseen最大点值/17, 自己最大点>=unseen最大点]` |

> 注：`unseen最大点值` 为索引 `idx + 3`（范围 `3..17`）除以 `17`，无未知牌时为 `0`。

### 4.2 动作向量（V3，`A × 53` float32）
对当前局面每个合法出牌 `mv` 编码一行：
- `[0, 11)` `type`：牌型 one-hot
- `[11, 26)` `counts`：本手出牌点数计数 / `MAX_COUNT`（PASS 全 0）
- `[26, 41)` `remaining`：`max(hand - move_counts, 0) / MAX_COUNT`
- `[41, 48)` `scalars`：`[size/33, left/33, is_pass, is_out, top_rank_val/17, bomb_len/8(仅BOMB), breaks_bomb]`
- `[48, 53)` `tactical`：`[is_bomb_on_teammate, is_pass_to_teammate, is_low_single_vs_ll1, beats_all_unseen_single, rem_distinct_ranks/15]`

### 4.3 叫地主特征（`80` 维 float32，拿底牌前 25 张）
- `[0, 15)`：`hand_25 / MAX_COUNT`
- `[15, 75)`：`4×15` 指示 `>=1, >=2, >=3, >=4`
- `[75, 80)`：`[min(炸弹数/4,1), 王数/4, 2的张数/8, min(对子及以上点数数/12,1), 3..A最长连张数/12]`

---

## 5. 最小推理示例

### Python（`onnxruntime`）
```python
import numpy as np
import onnxruntime as ort

roles = ["landlord", "farmer_down", "farmer_mid", "farmer_up"]
sessions = [ort.InferenceSession(f"training/export/ddz_{r}.onnx") for r in roles]
bid_sess = ort.InferenceSession("training/export/ddz_bidder.onnx")

# 叫地主（传入 4 个玩家各 25 张牌的特征 [4, 80]）
probs = bid_sess.run(None, {"hand_feat": bid_feats_4x80})[0]
landlord_id = int(np.argmax(probs))

# 出牌（传入 state_vec [1, 397] 与所有合法动作 action_mat [A, 53]）
role_idx = (current_player - landlord_id) % 4
scores = sessions[role_idx].run(None, {"state": state_1x397, "actions": actions_Ax53})[0]
best_move_idx = int(np.argmax(scores))
```

### TypeScript / 浏览器（`onnxruntime-web`）
```ts
import * as ort from 'onnxruntime-web';

const roles = ['landlord', 'farmer_down', 'farmer_mid', 'farmer_up'] as const;
const sessions = await Promise.all(
  roles.map(r => ort.InferenceSession.create(`/models/ddz_${r}.onnx`))
);

const roleIdx = (currentPlayer - landlordId + 4) % 4;
const out = await sessions[roleIdx].run({
  state: new ort.Tensor('float32', stateVec, [1, 397]),
  actions: new ort.Tensor('float32', actionsFlat, [legalMoves.length, 53]),
});
const scores = out.scores.data as Float32Array;
// 取 argmax(scores) 对应的 legalMoves[bestIdx]
```

> **提示**：前端亦可叠加极简“零失误安全护栏”：存在可一手走完的合法动作时直接打出，避免极端罕见局面出现低级漏杀。

---

## 6. 在新设备上校验前端编码器

读取 `training/export/golden_vectors.json`：
1. 对 `play_cases` 中每一项：用你的前端编码器生成 `stateVec` 和 `sample_actions` 的 `action_vec`，断言与文件中向量的最大绝对误差 `< 1e-5`；再喂给对应 `ddz_{role_name}.onnx`，断言输出得分与 `expected_score` 的误差 `< 1e-4`、`argmax` 与 `best_action_index` 一致。
2. 对 `bid_cases` 中每一项：编码 `hand_25`，断言与 `hand_feat` 最大误差 `< 1e-5`，经 `ddz_bidder.onnx` 得到的胜率与 `expected_win_prob` 误差 `< 1e-4`。
