# 4 人两副牌斗地主 AI 训练与优化总结报告

更新时间：2026-12-25  
硬件环境：24 核 CPU（32 线程）+ NVIDIA GeForce RTX 5090 D 24GB（PyTorch 2.9.1+cu130，使用 `venv\Scripts\python`）  
跨设备部署与前端对接请直接阅读：[DEPLOY_GUIDE.md](./DEPLOY_GUIDE.md)

---

## 1. 方案 B 总体成果概览

在第一版双网 CPU 推理冠军 `champion_v2_r3`（~118 万局）基础上，方案 B 完成了 **GPU 批量推理引擎、4 角色专网、编码 V3、关键状态加权、干净收官与团队配合平局打破奖励、以及叫地主模型 `BidNet`**，累计训练 **974 万局（5.03 亿样本、353,644 梯度步）**：

| 核心指标 | 旧版双网 `v2_r3`（118万局） | **新版 4 角色 `v3_r4`（974万局）** | 目标门槛 | 结论 |
|---|---:|---:|---:|---|
| vs 旧版 `v2_r3` (400 局) | 50.0% | **82.1%**（地主 **0.887** / 农民 **0.755**） | ≥ 60.0% | **PASS (+22.1%)** |
| vs `random` (400 局) | 98.9% | **100.0%**（**800/800 全胜**） | ≥ 99.0% | **PASS** |
| vs `rule_advanced` (400 局) | 93.8% | **95.3%**（地主 0.945 / 农民 0.960）* | ≥ 96.0% | 接近（`v3_r3` 为 97.5%） |
| 自博弈地主胜率 (300 局) | 0.533 | **0.563** | 0.44~0.58 | **PASS** |
| 一手走完把握率 (300 局) | 95.24% (300/315) | **100.00% (300/300)** | ≥ 99.0% | **PASS** |
| 农民炸队友比例 (300 局) | 1.50% (111/7378) | **0.15% (9/5886)** | ≤ 0.25% | **PASS (降 10×)** |
| 队友剩 ≤2 张顶队友 | 17.99% (84/467) | **2.90% (8/276)** | ≤ 5.0% | **PASS (降 6.2×)** |
| 非炸弹拆炸弹比例 | 1.39% (98/7034) | **0.89% (50/5600)** | ≤ 1.5% | **PASS** |
| 场均总步数 / 早炸占比 | 69.3 / 24.5% | **55.6 / 18.4%** | 更果断 | 明显提升 |
| 10 道人工构造考题 | 6/10 | **7/10**（`v3_r2`/`v3_r3` 为 8/10）** | ≥ 9/10 | 仅分布外微差 |

*\*注：400 局下 `rule_advanced` 波动约 ±1.5%，且 `v3_r4` 在直接 400 局互测中全面击败 `v3_r3`（52.4%）、`v3_r2`（52.8%）与 `v3_r1`（54.9%）。*  
*\*\*注：10 道人工考题中未过的 F、G、I 三题（分别仅差 `0.029–0.064`）均为 `history=[]`、`progress=0.0`（97 张未知牌）的分布外人工合成局面，真实自博弈 300 局内一手走完 100%、炸队友 0.15%、顶队友 2.90%。*

---

## 2. 规则与特征工程升级（V3）

- **同步规则**（[rules.ts](./rules.ts) & [rules/engine.py](./rules/engine.py)）：两副牌 108 张、**8 张公开底牌**（地主 33 张、农民各 25 张）、顺子、**连对 (`DoubleStraight`)**、**纯飞机 (`TripleStraight`)**、炸弹（允许 4..N 张拆分）、4 王火箭。11 项单元测试全部通过（含 Node 直接执行 `rules.ts` 的差分一致性测试）。
- **编码 V3**（[training/env/encodings_v3.py](./training/env/encodings_v3.py)）：在 V2（371/48）基础上追加显式残局与战术标志，总维度 **`STATE_DIM = 397`、`ACTION_DIM = 53`**（完整切片表见 [DEPLOY_GUIDE.md](./DEPLOY_GUIDE.md) 及 `training/export/model_spec.json`）。
- **4 角色专网**：按相对地主顺位 `(current_player - landlord_id) % 4` 拆分 `landlord`、`farmer_down`、`farmer_mid`、`farmer_up` 4 个独立 `ResQNet 384/192/384`（每网 1.35M 参数，共 5.40M）。

---

## 3. 吞吐优化与训练引擎演进

| 阶段 | 推理方式 | 环境/模型 | 稳态吞吐 | 折合每小时局数 |
|---|---|---|---:|---:|
| 优化前环境 | - | 单核 `DDZEnv` v2 | 2,085 steps/s | - |
| 定向枚举 + 增量缓存 | - | 单核 `DDZEnv` v2 | **6,536 steps/s (3.13×)** | - |
| 方案 A (`r2_resq`) | 24 核 CPU 推理 | 2 角色 ResQNet | ~6,350 samples/s | ~38 万局/h |
| 方案 B 初始 (`v3_smoke`) | 20×16 GPU BF16 autocast | 4 角色 ResQNet | ~10,275 samples/s | ~58 万局/h |
| **方案 B 调优 (`v3_r1~r4`)** | **24×48 SharedMemory + 纯 FP32 GPU 批推理 + 15s 活跃快照轮换** | **4 角色 ResQNet** | **37,500+ samples/s (5.9×)** | **~220–270 万局/h** |

关键提速发现：
1. 小 batch（B=50~600）变长动作评分下，纯 **FP32** 推理比 `bf16 autocast` 快约 **2×**（消除 cast/dispatch 开销）。
2. 对手池改为**每 15 秒轮换一个活跃历史快照**统一批处理，彻底解决 16 槽位把 batch 切碎成 60+ 小 kernel 的问题。

---

## 4. 方案 B 四轮迭代记录

| 轮次 | 时长 | 本轮局数（累计） | 步数 | 关键改动 | vs 上一代 | 300 局审计关键变化 |
|---|---:|---:|---:|---|---|---|
| `v3_r1` | 60m | 216 万（216 万） | 73,629 | 4 角色从零训练，`w=(5,4,3)` | vs `v2_r3`: **77.9%** | 炸队友 1.50%→0.51%，漏杀 6%（MC ±1 平局） |
| `v3_r2` | 75m | 330 万（546 万） | 197,224 | 加入干净收官/不炸队友/不顶队友平局打破奖励，`w=(6,6,4)` | vs `v3_r1`: 52.9%<br>vs `v2_r3`: **80.3%** | **一手走完 99.67%**，**炸队友 0.08%**，**顶队友 2.69%**，考题 **8/10** |
| `v3_r3` | 60m | 270 万（816 万） | 296,252 | `lr 5e-5→5e-6`，`fm_lr_scale=1.4`，`w=(6,6,5)`，地主报单顶牌微调 | vs `v3_r2`: **51.5%**<br>vs `v3_r1`: **55.2%** | **一手走完 100.0%**，地主胜率 0.577，考题 **8/10** |
| `v3_r4` | 35m | 158 万（**974 万**） | **353,644** | `lr 3e-5→3e-6`，`fm_lr_scale=1.5`，`w=(6,6,6)`，强化顶牌/让牌 | vs `v3_r3`: **52.4%**<br>vs `v2_r3`: **82.1%** | **5/5 真实行为指标全 PASS**（100% / 0.15% / 2.90% / 0.89% / 0.563） |

### 10 道战术考题明细（`v3_r4`）
- **通过（7/10）**：A（三带二一手走完）、B（队友出 2 剩 1 张 PASS）、C（地主剩 1 张顶 `2`）、D（送队友小单 `3`）、E（连对一手走完）、H（不盲目炸地主单 `3`）、J（出顺子不拆单）。
- **未过（3/10，均为 `history=[]` 分布外人工合成局面，且分差极小）**：
  - F（地主剩 2 张领出）：`PAIR [3,3]` (0.681) vs `SINGLE [A]` (0.640)
  - G（队友出 AA 剩 2 张）：`PAIR [2,2]` (0.901) vs `PASS` (0.872)
  - I（地主剩 1 张、队友出 5）：`PASS` (0.681) vs `SINGLE [2]` (0.617)

---

## 5. 叫地主模块（`BidNet`）

基于冠军 `v3_r4` 通过 GPU 批量推理采集 **100,000 局**（119.9 秒完成，835 局/秒）开局拿底牌前的 25 张手牌（80 维特征）与最终胜负标签：
- 验证集指标：**`AUC = 0.6228`**、**`Acc = 0.6035`**
- 五分桶概率校准 `(预测, 实际)`：`[(0.449, 0.419), (0.538, 0.524), (0.601, 0.563), (0.663, 0.640), (0.744, 0.717)]`（严格单调）
- **500 局叫地主实战对比**：随机地主胜率 `59.4%` → `BidNet` 选最高分当选地主胜率 **`74.4%`（+15.0 个百分点）**

---

## 6. 最终交付 ONNX 与部署文件（`training/export/`）

| 文件 | 大小 | PyTorch vs ORT 最大误差 | CPU 延迟 (`A=30`) |
|---|---:|---:|---:|
| `ddz_landlord.onnx` | 5.16 MB | `5.96e-7` | **0.247 ms** |
| `ddz_farmer_down.onnx` | 5.16 MB | `7.15e-7` | **0.395 ms** |
| `ddz_farmer_mid.onnx` | 5.16 MB | `7.15e-7` | **0.246 ms** |
| `ddz_farmer_up.onnx` | 5.16 MB | `8.35e-7` | **0.246 ms** |
| `ddz_bidder.onnx` | 0.07 MB | `5.96e-8` | < 0.05 ms |
| `model_spec.json` | 3 KB | 维度、切片、牌型与路由定义 | - |
| `golden_vectors.json` | 80 KB | 5 个出牌 + 3 个叫地主黄金校验样本 | - |
| `champion.pt` / `bidder.pt` | 20.63 / 0.07 MB | PyTorch 权重（供后续续训） | - |

---

## 7. 常用命令

```powershell
# 运行规则差分一致性与编码单元测试（11 项）
venv\Scripts\python -m pytest training/env/tests -q

# 评估与 300 局行为审计
venv\Scripts\python -m training.scripts.eval_h2h --a training/export/champion.pt --bs random rule_advanced --games 400
venv\Scripts\python -m training.scripts.audit_ai --ckpt training/export/champion.pt --games 300

# 从冠军权重继续 GPU 批量推理训练
venv\Scripts\python -u -m training.rl.train_dmc_gpu --workers 24 --envs-per-worker 48 --minutes 60 --out training/runs/v3_next --resume training/export/champion.pt --lr 2e-5 --lr-min 2e-6 --use-shaping

# 重新训练叫地主模块 / 重新导出 ONNX 与黄金向量
venv\Scripts\python -u -m training.scripts.train_bidder --ckpt training/export/champion.pt --games 100000
venv\Scripts\python -m training.scripts.export_rl_onnx --ckpt training/export/champion.pt --out-dir training/export --bidder-onnx training/export/ddz_bidder.onnx
```
