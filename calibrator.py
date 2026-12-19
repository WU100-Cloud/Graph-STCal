"""Graph-smoothed frequency-domain test-time calibrator."""

import numpy as np
import torch
from torch import nn


class FreqCalibrator(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        adj: np.ndarray,
        groups: int = 2,
        graph_alpha: float = 0.3,
        use_amplitude: bool = True,
        use_phase: bool = True,
        use_bias: bool = True,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.horizon = horizon
        bin_count = horizon // 2 + 1
        if not 1 <= groups <= bin_count:
            raise ValueError(f"groups must be between 1 and {bin_count} for horizon={horizon}")
        self.groups = groups
        self.graph_alpha = graph_alpha
        self.use_amplitude = use_amplitude
        self.use_phase = use_phase
        self.use_bias = use_bias

        self.register_buffer("adj_norm", torch.from_numpy(adj.astype(np.float32)))

        # Group 0 contains DC. Partition the remaining bins across every
        # configured group, so no calibration parameters are silently unused.
        group_ids = np.zeros(bin_count, dtype=np.int64)
        if self.groups > 1:
            remaining = bin_count - 1
            group_ids[1:] = 1 + np.arange(remaining) * (self.groups - 1) // remaining
        self.register_buffer("group_ids", torch.from_numpy(group_ids))

        self.lambda_a = nn.Parameter(torch.zeros(num_nodes, self.groups))
        self.lambda_p = nn.Parameter(torch.zeros(num_nodes, self.groups))
        self.bias = nn.Parameter(torch.zeros(num_nodes, 1))

    def _smooth(self, params: torch.Tensor) -> torch.Tensor:
        if self.graph_alpha <= 0.0:
            return params
        neighbor = torch.matmul(self.adj_norm, params)
        return (1.0 - self.graph_alpha) * params + self.graph_alpha * neighbor

    def forward(self, y_base: torch.Tensor) -> torch.Tensor:
        # y_base: [batch, nodes, horizon]
        spectrum = torch.fft.rfft(y_base, dim=-1)  # [batch, nodes, bins]
        amplitude = spectrum.abs()
        phase = spectrum.angle()

        lambda_a = self._smooth(self.lambda_a)  # [nodes, groups]
        lambda_p = self._smooth(self.lambda_p)  # [nodes, groups]

        if self.use_amplitude:
            scale = 1.0 + lambda_a[:, self.group_ids].unsqueeze(0)
            amplitude = amplitude * scale
        if self.use_phase:
            shift = lambda_p[:, self.group_ids].unsqueeze(0)
            phase = phase + shift

        calibrated = torch.polar(amplitude, phase)
        output = torch.fft.irfft(calibrated, n=self.horizon, dim=-1)
        if self.use_bias:
            output = output + self.bias.unsqueeze(0)
        return output
