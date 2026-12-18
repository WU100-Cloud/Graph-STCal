"""GCN-GRU base model for traffic forecasting."""

import torch
from torch import nn


class GraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [batch, nodes, in_dim], adj: [nodes, nodes]
        mixed = torch.matmul(adj, x)
        return self.linear(mixed)


class GCNGRU(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        input_len: int,
        output_len: int,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_len = input_len
        self.output_len = output_len
        self.hidden_dim = hidden_dim

        self.gcn = GraphConv(1, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.decoder = nn.Linear(hidden_dim, output_len)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [batch, nodes, input_len]
        batch, nodes, steps = x.shape

        gcn_out = []
        for t in range(steps):
            xt = x[:, :, t : t + 1]  # [batch, nodes, 1]
            gcn_out.append(self.gcn(xt, adj))  # [batch, nodes, hidden]

        seq = torch.stack(gcn_out, dim=0)  # [steps, batch, nodes, hidden]
        seq = seq.reshape(steps, batch * nodes, self.hidden_dim)
        _, hidden = self.gru(seq)  # hidden: [1, batch*nodes, hidden_dim]
        hidden = hidden[0].reshape(batch, nodes, self.hidden_dim)
        return self.decoder(hidden)  # [batch, nodes, output_len]
