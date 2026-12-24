"""
Baseline 评估：模型（或任意策略）对 随机 / 规则 的分角色胜率。

作为参照，同时输出 baseline 自己对打的胜率（地主 1 打 3 农民本身不公平，要看相对值）。

示例：
  python -m training.scripts.eval_baselines --ckpt training/checkpoints_rl/latest.pt --games 200
  python -m training.scripts.eval_baselines --baselines-only --games 200
"""
from __future__ import annotations

import argparse

from training.rl.eval_utils import ModelPolicy, RandomPolicy, RulePolicy, evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--baselines-only", action="store_true")
    args = ap.parse_args()

    rnd, rule_s, rule_a = RandomPolicy(1), RulePolicy("simple"), RulePolicy("advanced")
    opponents = [rnd, rule_s, rule_a]

    agents = []
    if args.ckpt and not args.baselines_only:
        agents.append(ModelPolicy.from_ckpt(args.ckpt, args.device))
    else:
        agents = [rule_a, rule_s, rnd]

    print(f"{'agent':32s} {'opponent':14s} {'as_landlord':>12s} {'as_farmers':>11s}  (games={args.games})")
    for ag in agents:
        for op in opponents:
            if ag is op:
                continue
            r = evaluate(ag, op, args.games)
            print(f"{ag.name[-32:]:32s} {op.name:14s} {r['as_landlord']:12.3f} {r['as_farmers']:11.3f}", flush=True)


if __name__ == "__main__":
    main()
