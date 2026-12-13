"""AlphaZero Policy-Value ResNet 架構（含 SE-Block 與雙輸出頭）。"""

from __future__ import annotations

import torch
import torch.nn as nn

from gomoku.config import GameConfig, ModelConfig


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力模組（有助於辨識五子棋全局威脅）。"""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        scale = self.pool(x).view(b, c)
        scale = self.fc(scale).view(b, c, 1, 1)
        return x * scale


class ResidualBlock(nn.Module):
    """標準 Conv-BN-ReLU-Conv-BN 殘差區塊（可選接 SEBlock）。"""

    def __init__(self, channels: int, use_se: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels) if use_se else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.relu(out + residual)
        return out


class PolicyValueNet(nn.Module):
    """15x15 五子棋雙頭策略價值網路。

    Input:
        x: Tensor of shape (B, C, board_size, board_size)
    Output:
        policy_logits: Tensor of shape (B, board_size^2) — 未經 softmax 的落子 logits
        value: Tensor of shape (B, 1) — tanh 後落於 [-1, 1] 的當前玩家勝率估計
    """

    def __init__(
        self,
        in_channels: int,
        board_size: int = 15,
        num_res_blocks: int = 10,
        num_channels: int = 128,
        use_se_block: bool = True,
        policy_head_channels: int = 2,
        value_head_channels: int = 1,
        value_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.board_size = board_size
        self.action_size = board_size * board_size
        self.num_res_blocks = num_res_blocks
        self.num_channels = num_channels
        self.use_se_block = use_se_block

        # Input stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, num_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(inplace=True),
        )

        # Residual tower
        self.res_tower = nn.Sequential(
            *(ResidualBlock(num_channels, use_se=use_se_block) for _ in range(num_res_blocks))
        )

        # Policy head
        self.policy_head = nn.Sequential(
            nn.Conv2d(num_channels, policy_head_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(policy_head_channels),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(policy_head_channels * self.action_size, self.action_size),
        )

        # Value head
        self.value_head = nn.Sequential(
            nn.Conv2d(num_channels, value_head_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(value_head_channels),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(value_head_channels * self.action_size, value_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(value_hidden_dim, 1),
            nn.Tanh(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @classmethod
    def from_config(cls, game_cfg: GameConfig, model_cfg: ModelConfig) -> PolicyValueNet:
        """依據 GameConfig 與 ModelConfig 建立網路實例。"""
        return cls(
            in_channels=game_cfg.input_channels,
            board_size=game_cfg.board_size,
            num_res_blocks=model_cfg.num_res_blocks,
            num_channels=model_cfg.num_channels,
            use_se_block=model_cfg.use_se_block,
            policy_head_channels=model_cfg.policy_head_channels,
            value_head_channels=model_cfg.value_head_channels,
            value_hidden_dim=model_cfg.value_hidden_dim,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trunk = self.res_tower(self.stem(x))
        policy_logits = self.policy_head(trunk)
        value = self.value_head(trunk)
        return policy_logits, value
