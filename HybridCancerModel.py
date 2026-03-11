import torch
import torch.nn as nn
import torch.nn.functional as F

from HeteroRGCN import HeteroRGCN
from TransformerEncoder import TransformerEncoder
from WaveletProcessor import WaveletProcessor


class HybridDCISModel(nn.Module):
    """
    Hybrid GNN-Transformer for DCIS/IBC classification.

    Architecture:
        1. WaveletProcessor  — methylation feature selection (fit once before training)
        2. HeteroRGCN        — local message passing over 4 node types
        3. TransformerEncoder — global context per node type with disease-stage token
        4. Mean pool + concat  — 4 x hidden_dim fused embedding
        5. MLP classifier     — 4-class logits
        6. Contrastive head   — NT-Xent loss for invasive-like DCIS discovery
    """

    def __init__(self, gene_dim, meth_dim, pathway_dim, immune_dim,
                 hidden_dim=128, num_classes=4, dropout=0.3, proj_dim=64):
        super().__init__()

        self.wavelet = WaveletProcessor(wavelet_type='haar', level=3)

        self.gene_proj = nn.Linear(1, hidden_dim)
        self.meth_proj = nn.Linear(1, hidden_dim)
        self.path_proj = nn.Linear(1, hidden_dim)
        self.imm_proj  = nn.Linear(1, hidden_dim)

        self.gnn = HeteroRGCN(hidden_dim=hidden_dim, num_layers=2, dropout=dropout)

        self.gene_transformer = TransformerEncoder(hidden_dim, hidden_dim, num_heads=4, num_layers=2)
        self.meth_transformer = TransformerEncoder(hidden_dim, hidden_dim, num_heads=4, num_layers=2)
        self.path_transformer = TransformerEncoder(hidden_dim, hidden_dim, num_heads=4, num_layers=2)
        self.imm_transformer  = TransformerEncoder(hidden_dim, hidden_dim, num_heads=4, num_layers=2)

        fusion_dim = hidden_dim * 4

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

        self.proj_head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, proj_dim)
        )

    def forward(self, data, stage_token=1):
        x_dict = {
            'gene':        self.gene_proj(data['gene'].x),
            'methylation': self.meth_proj(data['methylation'].x),
            'pathway':     self.path_proj(data['pathway'].x),
            'immune':      self.imm_proj(data['immune'].x),
        }

        x_dict = self.gnn(x_dict, data.edge_index_dict)

        gene_emb = self.gene_transformer(x_dict['gene'],        stage_token)
        meth_emb = self.meth_transformer(x_dict['methylation'], stage_token)
        path_emb = self.path_transformer(x_dict['pathway'],     stage_token)
        imm_emb  = self.imm_transformer( x_dict['immune'],      stage_token)

        h_fused = torch.cat([
            gene_emb.mean(dim=0),
            meth_emb.mean(dim=0),
            path_emb.mean(dim=0),
            imm_emb.mean(dim=0)
        ], dim=-1)

        logits = self.classifier(h_fused)
        z      = F.normalize(self.proj_head(h_fused), dim=-1)

        return logits, z, h_fused


class ContrastiveLoss(nn.Module):
    """
    Combined classification + supervised contrastive loss.
    loss = lambda_cls * CE + (1 - lambda_cls) * NT-Xent
    Reference: Khosla et al. (2020) NeurIPS.
    """

    def __init__(self, lambda_cls=0.6, temperature=0.07, num_classes=4):
        super().__init__()
        self.lambda_cls  = lambda_cls
        self.temperature = temperature
        self.ce          = nn.CrossEntropyLoss()

    def forward(self, logits, z, labels, progressor_labels=None):
        cls_loss   = self.ce(logits, labels)
        sup_labels = progressor_labels if progressor_labels is not None else labels
        contr_loss = self._ntxent(z, sup_labels)
        total      = self.lambda_cls * cls_loss + (1 - self.lambda_cls) * contr_loss
        return total, cls_loss, contr_loss

    def _ntxent(self, z, labels):
        n = z.shape[0]
        if n < 2:
            return torch.tensor(0.0, requires_grad=True, device=z.device)

        sim = torch.mm(z, z.t()) / self.temperature
        labels = labels.view(-1, 1)
        pos_mask = (labels == labels.t()).float()
        pos_mask.fill_diagonal_(0)
        neg_mask = 1.0 - pos_mask
        neg_mask.fill_diagonal_(0)

        exp_sim     = torch.exp(sim)
        neg_sum     = (exp_sim * neg_mask).sum(dim=1, keepdim=True) + 1e-8
        log_prob    = sim - torch.log(neg_sum)
        pos_count   = pos_mask.sum(dim=1).clamp(min=1)
        loss        = -(log_prob * pos_mask).sum(dim=1) / pos_count

        return loss.mean()
