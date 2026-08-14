# -*- coding: utf-8 -*-
"""SET-SVD-1D-CNN: 论文 Table 4 对应的轻量 1D-CNN。

  Input                     (B, 1, 230)
  Conv1d(1, 64, k=2)       (B, 64, 229)
  ReLU
  Transpose                 (B, 229, 64)
  Linear(64, 16) + ReLU     (B, 229, 16)   ← Time-distributed Dense
  Transpose                 (B, 16, 229)
  MaxPool1d(k=2)            (B, 16, 114)
  Flatten                   (B, 1824)
  Dropout(p=0.2)
  Linear(1824, 2)           (B, 2) logits
"""

import torch
import torch.nn as nn
from typing import Tuple


class SETSVD1DCNN(nn.Module):
    """SET-SVD-1D-CNN 模型 (Ra et al., 2023, Table 4)。

    Args:
        input_length: 输入序列长度 (默认 230)
        conv_filters: 卷积滤波器数量
        conv_kernel_size: 卷积核大小
        hidden_dim: Time-distributed Dense 的隐藏单元数
        pool_size: 池化窗口大小
        dropout: Dropout 概率
        num_classes: 输出类别数
    """

    def __init__(
        self,
        input_length: int = 230,
        conv_filters: int = 64,
        conv_kernel_size: int = 2,
        hidden_dim: int = 16,
        pool_size: int = 2,
        dropout: float = 0.2,
        num_classes: int = 2,
    ):
        super().__init__()

        self.conv1 = nn.Conv1d(1, conv_filters, kernel_size=conv_kernel_size)
        self.relu = nn.ReLU(inplace=True)

        # Time-distributed Dense: 对每个时间步应用相同的 Linear
        # 实现为 1x1 Conv1d: (B, 229, 64) → 先 transpose → Conv1d(64, 16, 1) → transpose back
        # 等价于对每个时间步的 64 维向量做 Linear(64, 16)
        self.time_dense = nn.Conv1d(conv_filters, hidden_dim, kernel_size=1)
        self.relu2 = nn.ReLU(inplace=True)

        conv_out_len = input_length - conv_kernel_size + 1  # 230 - 2 + 1 = 229
        self.pool = nn.MaxPool1d(kernel_size=pool_size)
        pool_out_len = conv_out_len // pool_size  # 229 // 2 = 114

        # 推导 flattened dim
        self._flattened_dim = hidden_dim * pool_out_len

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self._flattened_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: (B, 1, 230)

        Returns:
            (B, 2) logits
        """
        # Block 1: Conv1d
        x = self.conv1(x)          # (B, 64, 229)
        x = self.relu(x)

        # Block 2: Time-distributed Dense
        # 已经是 (B, C, T) 形式，1x1 Conv 即 time-distributed
        x = self.time_dense(x)     # (B, 16, 229)
        x = self.relu2(x)

        # Block 3: Pooling
        x = self.pool(x)           # (B, 16, 114)

        # Flatten + Classify
        x = torch.flatten(x, 1)    # (B, 1824)
        x = self.dropout(x)
        x = self.fc(x)             # (B, 2)

        return x

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
