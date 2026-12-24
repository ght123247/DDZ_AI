"""Q 评分网络：Q(state, action) -> 期望回报（所在队伍获胜=+1，失败=-1）。

支持两种结构：
- QNet (model_type="mlp")：轻量双塔 MLP，CPU actor 推理极快。
- ResQNet (model_type="resq")：带 LayerNorm + SiLU + 残差块的双塔网络，表达力与稳定性更强。

接口一致：
- forward(state: (N, S), actions: (N, K)) -> (N,)
- score_actions(state: (S,), actions: (A, K)) -> (A,)  （只算 1 次状态塔、A 次动作塔）
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class QNet(nn.Module):
    model_type = "mlp"

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        state_hidden: int = 512,
        action_hidden: int = 256,
        head_hidden: int = 512,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.arch = dict(state_hidden=state_hidden, action_hidden=action_hidden, head_hidden=head_hidden)
        self.state_net = nn.Sequential(
            nn.Linear(state_dim, state_hidden), nn.ReLU(),
            nn.Linear(state_hidden, state_hidden), nn.ReLU(),
        )
        self.action_net = nn.Sequential(
            nn.Linear(action_dim, action_hidden), nn.ReLU(),
            nn.Linear(action_hidden, action_hidden), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(state_hidden + action_hidden, head_hidden), nn.ReLU(),
            nn.Linear(head_hidden, head_hidden // 2), nn.ReLU(),
            nn.Linear(head_hidden // 2, 1),
        )

    def forward(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """state: (N, S)，actions: (N, K) -> (N,)"""
        h = torch.cat([self.state_net(state), self.action_net(actions)], dim=-1)
        return self.head(h).squeeze(-1)

    @torch.no_grad()
    def score_actions(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """单个状态 state: (S,)，候选动作 actions: (A, K) -> (A,)"""
        hs = self.state_net(state.unsqueeze(0)).expand(actions.shape[0], -1)
        ha = self.action_net(actions)
        return self.head(torch.cat([hs, ha], dim=-1)).squeeze(-1)


class ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.act(self.fc1(self.norm(x))))
        return x + h


class ResQNet(nn.Module):
    model_type = "resq"

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        state_hidden: int = 512,
        action_hidden: int = 256,
        head_hidden: int = 512,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.arch = dict(state_hidden=state_hidden, action_hidden=action_hidden, head_hidden=head_hidden)
        self.state_net = nn.Sequential(
            nn.Linear(state_dim, state_hidden), nn.SiLU(),
            ResBlock(state_hidden),
            ResBlock(state_hidden),
        )
        self.action_net = nn.Sequential(
            nn.Linear(action_dim, action_hidden), nn.SiLU(),
            ResBlock(action_hidden),
        )
        self.head = nn.Sequential(
            nn.Linear(state_hidden + action_hidden, head_hidden), nn.SiLU(),
            ResBlock(head_hidden),
            nn.LayerNorm(head_hidden),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """state: (N, S)，actions: (N, K) -> (N,)"""
        h = torch.cat([self.state_net(state), self.action_net(actions)], dim=-1)
        return self.head(h).squeeze(-1)

    @torch.no_grad()
    def score_actions(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """单个状态 state: (S,)，候选动作 actions: (A, K) -> (A,)"""
        hs = self.state_net(state.unsqueeze(0)).expand(actions.shape[0], -1)
        ha = self.action_net(actions)
        return self.head(torch.cat([hs, ha], dim=-1)).squeeze(-1)


def build_model(
    model_type: str,
    state_dim: int,
    action_dim: int,
    state_hidden: int = 512,
    action_hidden: int = 256,
    head_hidden: int = 512,
) -> nn.Module:
    if model_type == "mlp":
        return QNet(state_dim, action_dim, state_hidden, action_hidden, head_hidden)
    if model_type == "resq":
        return ResQNet(state_dim, action_dim, state_hidden, action_hidden, head_hidden)
    raise ValueError(f"unknown model_type: {model_type!r}")


def make_checkpoint(model: nn.Module, step: int, extra: Optional[dict] = None) -> dict:
    ck = {
        "dual": False,
        "model_type": getattr(model, "model_type", "mlp"),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "state_dim": model.state_dim,
        "action_dim": model.action_dim,
        "arch": model.arch,
        "encoding": "v2",
        "step": step,
    }
    if extra:
        ck.update(extra)
    return ck


def make_dual_checkpoint(
    landlord: nn.Module, farmer: nn.Module, step: int, extra: Optional[dict] = None
) -> dict:
    ck = {
        "dual": True,
        "model_type": getattr(landlord, "model_type", "mlp"),
        "landlord": {k: v.detach().cpu() for k, v in landlord.state_dict().items()},
        "farmer": {k: v.detach().cpu() for k, v in farmer.state_dict().items()},
        "state_dim": landlord.state_dim,
        "action_dim": landlord.action_dim,
        "arch": landlord.arch,
        "encoding": "v2",
        "step": step,
    }
    if extra:
        ck.update(extra)
    return ck


def load_qnet(path: str, device: str = "cpu") -> nn.Module:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = build_model(ck.get("model_type", "mlp"), ck["state_dim"], ck["action_dim"], **ck["arch"])
    net.load_state_dict(ck["model"])
    return net.to(device).eval()


def load_role_nets(path: str, device: str = "cpu") -> tuple[nn.Module, nn.Module]:
    """加载 (landlord_net, farmer_net)；兼容旧版单网络与不同架构 checkpoint。"""
    ck = torch.load(path, map_location=device, weights_only=False)
    mt = ck.get("model_type", "mlp")
    if ck.get("dual"):
        ll = build_model(mt, ck["state_dim"], ck["action_dim"], **ck["arch"])
        fm = build_model(mt, ck["state_dim"], ck["action_dim"], **ck["arch"])
        ll.load_state_dict(ck["landlord"])
        fm.load_state_dict(ck["farmer"])
        return ll.to(device).eval(), fm.to(device).eval()
    net = build_model(mt, ck["state_dim"], ck["action_dim"], **ck["arch"])
    net.load_state_dict(ck["model"])
    net = net.to(device).eval()
    return net, net
