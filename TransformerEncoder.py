import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TransformerEncoder(nn.Module):
    """
    Transformer encoder with sinusoidal positional encoding
    and a learned disease-stage embedding (Normal=0, DCIS=1, IDC=2).
    Pathway-guided attention masking based on RGCN embedding similarity.
    """

    def __init__(self, input_dim, hidden_dim=128, num_heads=4,
                 num_layers=2, dropout=0.1, max_seq_len=512):
        super().__init__()

        self.input_proj    = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        self.stage_emb     = nn.Embedding(3, hidden_dim)
        self.pos_enc       = self._sinusoidal(max_seq_len, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm        = nn.LayerNorm(hidden_dim)

    def _sinusoidal(self, max_len, d_model):
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return nn.Parameter(pe.unsqueeze(0), requires_grad=False)

    def _attention_mask(self, x, pct=75):
        # block attention between nodes with low embedding similarity
        xn  = F.normalize(x, p=2, dim=-1)
        sim = torch.mm(xn, xn.t())
        thr = torch.quantile(sim.flatten(), pct / 100.0)
        mask = ~(sim >= thr)
        mask.fill_diagonal_(False)
        return mask

    def forward(self, x, stage_token=1):
        seq_len = x.shape[0]
        x = self.input_proj(x)
        x = x + self.pos_enc[:, :seq_len, :]
        x = x + self.stage_emb(torch.tensor(stage_token, device=x.device)).unsqueeze(0)

        mask = self._attention_mask(x.squeeze(0))
        x    = x.unsqueeze(0) if x.dim() == 2 else x
        out  = self.transformer(x, mask=mask.to(x.device))
        out  = self.norm(out.squeeze(0))

        return out
