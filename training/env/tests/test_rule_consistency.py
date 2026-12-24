import json
from pathlib import Path

import numpy as np

from training.env.ddz_env import DDZEnv


FIXTURE_PATH = Path(__file__).resolve().parents[2] / "rules" / "fixtures" / "front_end_cases.json"


def test_env_reset_and_basic_shapes() -> None:
    """
    基本健壮性测试：环境能 reset，状态/动作编码维度合理。
    该测试主要保证训练骨架不崩溃，后续你可以逐步增强与前端对齐的用例。
    """
    env = DDZEnv(encoding="v1")
    state_vec = env.reset(seed=42)

    assert isinstance(state_vec, np.ndarray)
    # V1 状态向量维度：15 + 15 + 3 + 2 + 4 + 1 = 40
    assert state_vec.shape == (40,)

    legal_actions = env.get_legal_actions()
    assert len(legal_actions) >= 1

    action_vecs = env.encode_actions(legal_actions)
    assert isinstance(action_vecs, np.ndarray)
    # v1：11 种牌型 one-hot + 15 维牌面计数
    assert action_vecs.shape[1] == 11 + 15


def test_front_end_cases_if_available() -> None:
    """
    如果存在从前端导出的典型局面 JSON，则加载并做简单一致性检查。

    约定 JSON 结构（可按需调整/扩展）：
    [
      {
        "description": "示例局面1",
        "expected_min_legal_actions": 1
      },
      ...
    ]
    """
    if not FIXTURE_PATH.exists():
        # 尚未提供前端用例文件时，测试通过即可。
        return

    with FIXTURE_PATH.open("r", encoding="utf-8") as f:
        cases = json.load(f)

    env = DDZEnv()
    for case in cases:
        # TODO: 根据 case 内容设置 env._internal_state，并比较前端给出的合法动作集合。
        # 目前先简单检查：环境在 reset 后至少能返回若干合法动作。
        _ = env.reset(seed=case.get("seed", 0))
        legal_actions = env.get_legal_actions()
        assert len(legal_actions) >= case.get("expected_min_legal_actions", 1)


