"""Streaming FIFO queue and online calibrator updates."""

from collections import deque

import torch
from torch import nn


class OnlineEvaluator:
    def __init__(
        self,
        model: nn.Module,
        calibrator: nn.Module,
        adj: torch.Tensor,
        queue_len: int = 6,
        lr: float = 1e-4,
    ):
        self.model = model
        self.calibrator = calibrator
        self.adj = adj
        self.queue_len = queue_len
        self.queue = deque()
        self.optimizer = torch.optim.SGD(calibrator.parameters(), lr=lr)

    @torch.no_grad()
    def predict(self, x: torch.Tensor):
        base = self.model(x, self.adj)
        calibrated = self.calibrator(base)
        return base, calibrated

    def update(self, x: torch.Tensor, base: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
        self.queue.append((x.detach(), base.detach(), target.detach(), mask.detach()))
        if len(self.queue) <= self.queue_len:
            return

        old_x, old_base, old_target, old_mask = self.queue.popleft()
        if old_mask.sum().item() == 0:
            return
        self.optimizer.zero_grad()
        calibrated = self.calibrator(old_base)
        loss = ((calibrated - old_target).abs() * old_mask).sum() / old_mask.sum()
        loss.backward()
        self.optimizer.step()
