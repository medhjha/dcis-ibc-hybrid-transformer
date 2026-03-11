import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv


class HeteroRGCN(nn.Module):
    """
    Heterogeneous relational GCN for four node types:
    gene, methylation, pathway, immune.
    Uses PyG HeteroConv with SAGEConv per relation type.
    """

    RELATIONS = [
        ('gene',        'interacts',                'gene'),
        ('gene',        'belongs_to',               'pathway'),
        ('methylation', 'regulates',                'gene'),
        ('gene',        'drives',                   'immune'),
        ('pathway',     'activates',                'immune'),
        ('methylation', 'epigenetically_regulates', 'pathway'),
    ]

    def __init__(self, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout    = dropout

        self.conv_layers = nn.ModuleList([
            HeteroConv(
                {rel: SAGEConv((-1, -1), hidden_dim) for rel in self.RELATIONS},
                aggr='mean'
            )
            for _ in range(num_layers)
        ])

        self.layer_norms = nn.ModuleDict({
            ntype: nn.LayerNorm(hidden_dim)
            for ntype in ['gene', 'methylation', 'pathway', 'immune']
        })

        self.drop = nn.Dropout(dropout)

    def forward(self, x_dict, edge_index_dict):
        for conv in self.conv_layers:
            x_new = conv(x_dict, edge_index_dict)
            x_dict = {}
            for ntype, h in x_new.items():
                h = F.leaky_relu(h, negative_slope=0.2)
                if ntype in self.layer_norms:
                    h = self.layer_norms[ntype](h)
                h = self.drop(h)
                x_dict[ntype] = h
        return x_dict
