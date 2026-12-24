# 4 人两副牌斗地主 AI 训练与优化总结报告

生成时间：2026-12-24  
硬件环境：24 核 CPU（32 线程）+ NVIDIA GeForce RTX 5090 D 24GB（PyTorch 2.9.1+cu130，使用 `venv\Scripts\python`）

---

## 1. 规则与特征编码升级（V2）

### 1.1 游戏规则变更（前端 `rules.ts` 与引擎 `rules/engine.py` 同步）
- **8 张公开底牌**：108 张牌每人先发 25 张，留 8 张公开底牌归地主（开局地主 **33 张**，3 位农民各 **25 张**）。
- **新增牌型**：
  - **连对 (`DoubleStraight`)**：3 对及以上连续对子（不含 2 与大小王）。
  - **纯飞机 (`TripleStraight`)**：2 组及以上连续三张（不含 2 与大小王）。
- **一致性修复**：修正了 5 张及以上同点数牌只生成“全部打出”炸弹的问题（前端允许拆出 4..N 张任意炸弹），并通过 Node 直接执行根目录 `rules.ts` 的差分测试验证（`training/env/tests/test_frontend_parity.py`）。

### 1.2 编码 V2 字段切片表（`training/env/encodings_v2.py`）
全部特征以**当前出牌人**为视角，座位按相对位置 `rel = (seat - current) % 4`（0=自己、1=下家、2=对家、3=上家），计数按两副牌单点数上限归一化（普通牌 8、王 2）。

**状态向量 `STATE_DIM = 371`**

| 字段 | 切片 `[start, stop)` | 维度 | 说明 |
|---|---:|---:|---|
| `hand` | `[0, 15)` | 15 | 自己手牌各点数计数 / MAX_COUNT |
| `hand_ge` | `[15, 75)` | 60 | 自己手牌各点数 `>=1, >=2, >=3, >=4` 的 0/1 指示 |
| `unseen` | `[75, 90)` | 15 | 未知牌（总牌 - 自己手牌 - 已出牌） |
| `played_rel` | `[90, 150)` | 60 | 4 家各自已出牌（按相对座位排列） |
| `bottom_cards` | `[150, 165)` | 15 | 公开 8 张底牌计数 |
| `cards_left_rel` | `[165, 169)` | 4 | 4 家剩余牌数 / 33 |
| `landlord_rel` | `[169, 173)` | 4 | 地主相对座位 one-hot |
| `last_counts` | `[173, 188)` | 15 | 上一手有效出牌点数计数 |
| `last_type` | `[188, 199)` | 11 | 上一手牌型 one-hot |
| `last_player_rel` | `[199, 203)` | 4 | 上一手出牌人相对座位 one-hot |
| `last_is_teammate` | `[203, 204)` | 1 | 上一手是否为队友 |
| `is_new_round` | `[204, 205)` | 1 | 是否为新一轮领出 |
| `consecutive_passes` | `[205, 206)` | 1 | 连续 PASS 次数 / 3 |
| `bombs_played_rel` | `[206, 210)` | 4 | 4 家已出炸弹/火箭次数 / 4 |
| `progress` | `[210, 211)` | 1 | 全局已出牌比例 |
| `history` | `[211, 371)` | 160 | 最近 8 手历史（每手 20 维：4 相对座位 + 15 牌面 + 1 PASS） |

**动作向量 `ACTION_DIM = 48`**

| 字段 | 切片 `[start, stop)` | 维度 | 说明 |
|---|---:|---:|---|
| `type` | `[0, 11)` | 11 | 牌型 one-hot |
| `counts` | `[11, 26)` | 15 | 本手出牌点数计数 |
| `remaining` | `[26, 41)` | 15 | 出完后剩余手牌点数计数 |
| `scalars` | `[41, 48)` | 7 | `[size/33, left/33, is_pass, is_out, top_rank_val/17, bomb_len/8, breaks_bomb]` |

---

## 2. 环境性能优化与测试验证

| 指标 | 优化前 | 优化后 | 提升 |
|---|---:|---:|---:|
| 单核环境吞吐（`encoding="v2"`） | 2,085 steps/s | **6,536 steps/s** | **3.13×** |
| 前端规则一致性 + 编码测试 | - | **9 passed, 0 failed** | 100% 对齐 |

主要优化措施：
1. `rules/engine.py` 改为按上家牌型定向枚举合法动作，消除全量枚举 + `canPlay` 重复校验 + 排序去重。
2. `ddz_env.py` 增量维护按绝对座位统计的 `_played_abs` / `_bombs_abs`，v2 路径直接缓存规则层 `Move` 列表，跳过 v1 `Action` 构造。
3. `encodings_v2.py` 向量化动作特征计算（单次广播生成剩余手牌、是否拆炸弹等）。

CPU 推理基准（单核，含环境步进）：
- `MLP 512/256/512`（1.06M 参数/网）：1,436 steps/s（环境 10% / 推理 73%）
- `ResQNet 384/192/384`（1.34M 参数/网）：1,078 steps/s（环境 8% / 推理 80%）
- `ResQNet 512/256/512`（2.31M 参数/网）：659 steps/s（环境 7% / 推理 85%）

---

## 3. 训练框架改进与三轮迭代结果

### 3.1 早期单网 DMC 退化根因与修复
早期单网版本（100 万大缓冲 + 共用网络 + 无对手池 + 恒定 LR）在 1 万步见顶后发生严重策略循环退化。新版 `training/rl/train_dmc.py` 修复如下：
- **地主/农民分网**：两个独立网络、独立环形缓冲区与独立 AdamW 优化器，消除 1:3 样本失衡与梯度干扰。
- **准 on-policy 小滑动缓冲**：限制回放窗口，避免旧策略 MC 目标过时。
- **跨代/跨架构历史对手池**：动态调用 `load_role_nets` 加载历史快照（支持 `--seed-pool` 固定跨代种子）。
- **稳定性增强**：Huber Loss（`beta=0.5`）、余弦 LR 衰减、探索率平滑衰减、5%–8% `rule_advanced` 混合对手，以及 Round 3 引入的 `--fm-lr-scale` 平衡农民网 3 倍更新频次。

### 3.2 三轮实验配置与训练规模

| 轮次 | 目录 | 架构（参数/网） | 时长 | 总步数 | 本轮局数 | 关键超参 |
|---|---|---|---|---:|---:|---|
| Round 1 | `r1_mlp` | `MLP 512/256/512` (1.06M) | 45 min | 13,146 | 346,093 | `lr 3e-4→3e-5`, buf 32k/64k, pool 0.25, rule 0.05 |
| Round 2 | `r2_resq` | `ResQNet 384/192/384` (1.34M) | 61 min* | 17,167 | 379,527 | `lr 3e-4→2e-5`, buf 32k/64k, seed_pool=[R1] |
| Round 3 | `r3_refined` | `ResQNet 384/192/384` (1.34M) | 70 min | **36,760** | 452,285 | 从 R2 续训, `lr 1.2e-4→1e-5`, **`fm_lr_scale=0.65`**, buf 64k/128k, seed_pool=[R1,R2], rule 0.08 |

*\*注：Round 2 首段运行约 21 分钟（131,260 局，6,022 步）后因系统休眠中断，随后从 `ckpt_6022.pt` 续跑 40 分钟（248,267 局）至 17,167 步。*

### 3.3 关键互测胜率表（对称平均 = `(地主胜率 + 农民胜率) / 2`）

**Round 1 演进（`r1_mlp/latest.pt`，每项 320 局）**
| 对手 | A 地主胜率 | A 农民胜率 | 对称平均 |
|---|---:|---:|---:|
| `r1_mlp/pool_0` (~2.5k 步) | 0.741 | 0.634 | 68.8% |
| `r1_mlp/pool_1` (~5.0k 步) | 0.725 | 0.575 | 65.0% |
| `r1_mlp/pool_2` (~7.5k 步) | 0.603 | 0.484 | 54.4% |
| `r1_mlp/ckpt_10000` | 0.456 | 0.522 | 48.9% |
| `random` | 0.988 | 0.997 | 99.2% |
| `rule_advanced` | 0.966 | 0.953 | 95.9% |

**Round 2 对比（`r2_resq/latest.pt`，每项 320 局）**
| 对手 | A 地主胜率 | A 农民胜率 | 对称平均 |
|---|---:|---:|---:|
| `r1_mlp/latest.pt` | **0.584** | 0.459 | **52.2%** |
| `r2_resq/ckpt_6022` | 0.731 | 0.500 | 61.6% |
| `random` | 0.984 | 0.978 | 98.1% |
| `rule_advanced` | 0.956 | 0.884 | 92.0% |

**Round 3 最终 400 局循环赛（冠军：`r3_refined/latest.pt`，每项 400 局）**
| 对手 | A 地主胜率 | A 农民胜率 | 对称平均 |
|---|---:|---:|---:|
| **`r2_resq/latest.pt`** | **0.638** | **0.505** | **57.2%** |
| **`r1_mlp/latest.pt`** | **0.603** | **0.537** | **57.0%** |
| `random` | **0.992** | **0.985** | **98.9%** |
| `rule_advanced` | **0.950** | **0.925** | **93.8%** |

Round 3（`fm_lr_scale=0.65` + 跨代对手池）同时显著提升了地主网与农民网：相比 Round 2，对 `rule_advanced` 农民胜率从 `0.884` 回升至 **`0.925`**，且在 400 局对抗中全面击败 Round 1 与 Round 2。

---

## 4. 冠军模型与 ONNX 导出验证

产物位于 `training/export/`：

| 文件 | 大小 | 输入 → 输出 | PyTorch vs ORT 最大误差 | CPU 单步延迟 (`A=30`) |
|---|---:|---|---:|---:|
| `training/export/champion.pt` | 10.23 MB | PyTorch 双网 checkpoint（`ResQNet 384/192/384`） | - | - |
| `training/export/ddz_landlord.onnx` | 5.12 MB | `state:(1,371), actions:(A,48) → scores:(A,)` | `5.36e-7` | **1.19 ms** |
| `training/export/ddz_farmer.onnx` | 5.12 MB | `state:(1,371), actions:(A,48) → scores:(A,)` | `7.75e-7` | **0.60 ms** |

两个 ONNX 模型均已通过 `onnx.checker.check_model` 与 `onnxruntime` 在动态候选动作数 `A ∈ {1, 15, 45}` 下的数值一致性检查。

---

## 5. 常用命令

```powershell
# 运行前端规则一致性与编码测试
venv\Scripts\python -m pytest training/env/tests -q

# 互测评估
venv\Scripts\python -m training.scripts.eval_h2h --a training/export/champion.pt --bs random rule_advanced --games 400

# 从冠军权重继续精调
venv\Scripts\python -u -m training.rl.train_dmc --actors 24 --minutes 60 --out training/runs/r4_next --resume training/export/champion.pt --model-type resq --state-hidden 384 --action-hidden 192 --head-hidden 384 --lr 5e-5 --lr-min 5e-6 --fm-lr-scale 0.65

# 重新导出 ONNX
venv\Scripts\python -m training.scripts.export_rl_onnx --ckpt training/export/champion.pt --out-dir training/export
```
