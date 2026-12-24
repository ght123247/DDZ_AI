## 训练与评估使用说明（M0 + M1）

本文件说明当前训练流水线的使用方式，以及 M0（规则环境）和 M1（行为克隆 + ONNX 导出）的完成情况。

---

## 环境准备

- **安装依赖**（建议使用虚拟环境）：

```bash
pip install -r requirements.txt
```

- **目录约定**：
  - 行为克隆数据集默认保存在 `training/data/bc_dataset_v1.npz`
  - 行为克隆 checkpoint 默认保存在 `training/checkpoints/`
  - ONNX 导出模型默认保存在 `training/export/bc_scorer_v1.onnx`

---

## M0：规则环境与自博弈（已完成基础版本）

- 规则逻辑：见 `rules/engine.py` 与 `rules/README.md`，实现了两副牌四人斗地主的完整规则、牌型识别与合法出牌生成。
- 训练环境封装：见 `training/env/ddz_env.py`，将规则层封装成便于自博弈和后续 RL 使用的环境。
- 一致性与健壮性测试：见 `training/env/tests/test_rule_consistency.py`，通过固定种子随机 roll-out 验证：
  - 对局能够在有限步数内结束；
  - 始终存在合法动作，不会出现死循环或“无合法动作”异常。

运行环境单元测试示例：

```bash
python -m pytest training/env/tests/test_rule_consistency.py
```

---

## M1：行为克隆（BC）训练（已完成基础版本）

### 1. 自博弈数据生成

- 脚本：`training/scripts/generate_bc_data.py`
- 作用：使用规则策略在 `DDZEnv` 上自博弈，采集状态与规则策略选择的动作，用于行为克隆。
- 输出：一个 `.npz` 文件，默认路径为 `training/data/bc_dataset_v1.npz`，包含字段：
  - `states`: (N, S) 状态向量
  - `actions`: (M, K) 动作特征向量
  - `chosen_indices`: (N,) 每个状态下被规则策略选中的动作在该状态对应动作子段中的索引
  - `action_offsets`: (N,) 每个状态对应的动作子段起始下标
  - `action_lengths`: (N,) 每个状态对应的合法动作数量

示例命令：

```bash
python -m training.scripts.generate_bc_data \
  --num_games 1000 \
  --out training/data/bc_dataset_v1.npz
```

> 注：具体参数名称以脚本内 argparse 定义为准。

### 2. 行为克隆训练

- 脚本：`training/scripts/run_bc.py`
- 模型：`training/models/mlp_scorer.py` 中的 `MLPScorer`，评分网络结构为：
  - 输入：`state_vec` (S) 与 `action_vec` (K) 拼接得到 (S+K)
  - 网络：Linear → ReLU → Linear → ReLU → Linear(1)
  - 前向：对每个状态的所有合法动作分别打分，输出 shape 为 (batch, num_actions)
- 训练目标：CrossEntropyLoss，使得规则策略选择的动作得分最高。

示例命令：

```bash
python -m training.scripts.run_bc \
  --dataset training/data/bc_dataset_v1.npz \
  --out_dir training/checkpoints \
  --batch_size 32 \
  --lr 1e-3 \
  --epochs 5 \
  --device cpu
```

训练过程中会在 `training/checkpoints` 目录下保存若干 `.pt` checkpoint，文件名类似 `bc_epoch_1.pt`、`bc_epoch_2.pt` 等。

---

## 模型评估（规则策略 vs BC 模型）

- 脚本：`training/scripts/eval_vs_rule.py`
- 作用：在完整规则环境上对比：
  - 一定局数内，行为克隆模型控制固定座位（例如座位 0），其余座位使用规则策略；
  - 统计胜率、平均局长等指标。

示例命令（以某个 checkpoint 为例）：

```bash
python -m training.scripts.eval_vs_rule \
  --ckpt training/checkpoints/bc_epoch_5.pt \
  --num_games 500 \
  --device cpu
```

输出中会包含：
- 模型控制座位在地主/农民身份下的胜率统计；
- 平均局长等辅助指标。

---

## ONNX 导出（已打通基础流程）

### 1. 导出脚本

- 脚本：`training/scripts/export_onnx.py`
- 输入 checkpoint：形如 `training/checkpoints/bc_epoch_X.pt`
- 输出 ONNX：默认路径为 `training/export/bc_scorer_v1.onnx`

核心接口：

- `load_scorer(ckpt_path, device)`：从 checkpoint 中读取 `state_dim` 和 `action_dim`，构建并加载 `MLPScorer`。
- `export_to_onnx(ckpt_path, onnx_path, device)`：
  - 构造 dummy 输入：
    - `state`: shape 为 `(1, state_dim)`
    - `actions`: shape 为 `(1, A, action_dim)`，当前 dummy 中使用 A=4 作为占位，实际前端推理时 A 由合法动作数量决定；
  - 调用 `torch.onnx.export` 导出计算图，定义动态维度：
    - `state`: batch 维可变；
    - `actions`: batch 维和 `num_actions` 维可变；
    - `scores`: batch 维和 `num_actions` 维可变；
  - 使用 `onnx.checker` 做模型合法性检查；
  - 使用 `onnxruntime` 做一次前向验证，确认输出形状为 `(batch, num_actions)`。

### 2. 导出命令示例

```bash
python -m training.scripts.export_onnx \
  --ckpt training/checkpoints/bc_epoch_5.pt \
  --out training/export/bc_scorer_v1.onnx \
  --device cpu
```

注意：
- 脚本会自动创建 `--out` 对应路径的父目录（如 `training/export/`），无需手动创建。
- 导出成功后会在终端打印：
  - ONNX 文件保存路径；
  - `onnxruntime` 前向推理的输出形状（应为 `(1, num_actions)`）。

### 3. 前端推理对接要点

- 模型输入：
  - `state`: 当前玩家的信息状态编码向量（与 `generate_bc_data.py`/`DDZEnv` 中一致）。
  - `actions`: 当前所有合法动作的动作特征向量拼成的三维张量 `(1, A, K)`。
- 模型输出：
  - `scores`: shape `(1, A)`，每个合法动作对应一个分数。
- 前端推理流程示意：
  1. 前端规则引擎生成当前合法出牌集合 `Move[]`；
  2. 将每个 `Move` 编码为动作特征向量 `action_vec`；
  3. 组织得到 `state` 与 `actions` 两个输入张量；
  4. 使用 ONNX Runtime Web 或其他推理引擎加载 `bc_scorer_v1.onnx`，执行前向；
  5. 对输出 `scores` 取 `argmax` 或做 softmax 采样，选择最终出牌。

---

## 当前完成情况小结（M0 + M1）

- **M0：规则环境与自博弈**：
  - 已实现完整规则引擎与训练环境封装；
  - 已有基础一致性测试，随机自博弈不会死循环，且总能找到合法动作。
- **M1：行为克隆 + ONNX 导出**：
  - 已完成规则策略自博弈数据采集脚本；
  - 已完成基于 `MLPScorer` 的 BC 训练脚本；
  - 已完成与规则策略对战的评估脚本；
  - 已打通 ONNX 导出与 onnxruntime 前向验证流程，可直接对接前端推理。

