import torch
from torch_geometric.data import HeteroData
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class DCISDataset:
    """
    Heterogeneous graph dataset for DCIS/IBC multi-omics study.
    Four node types: gene, methylation, pathway, immune.
    """

    STAGE_TOKENS = {'Normal': 0, 'DCIS': 1, 'IDC': 2}

    IMMUNE_CELL_TYPES = [
        'CD8_T_cells', 'CD4_T_cells', 'Tregs',
        'M1_Macrophages', 'M2_Macrophages',
        'NK_cells', 'B_cells', 'Neutrophils',
        'Cancer_Associated_Fibroblasts', 'Endothelial_cells'
    ]

    def __init__(self, gene_expr_path, methylation_path, pathway_path,
                 immune_path, label_path, progressor_path=None):

        self.gene_expr    = pd.read_csv(gene_expr_path, index_col=0)
        self.methylation  = pd.read_csv(methylation_path, index_col=0)
        self.pathway_acts = pd.read_csv(pathway_path, index_col=0)
        self.immune_frac  = pd.read_csv(immune_path, index_col=0)
        self.labels_df    = pd.read_csv(label_path, index_col=0)

        self.progressor_labels = None
        if progressor_path is not None:
            prog_df = pd.read_csv(progressor_path, index_col=0)
            self.progressor_labels = prog_df['progressor'].to_dict()

        self._preprocess()
        self._edge_cache = {}

    def _preprocess(self):
        # log1p normalise gene expression
        # skip if data already log-normalised from R
        self.gene_expr = np.log1p(self.gene_expr)

        # beta to M-value conversion - only if values are in [0,1]
        bmin = self.methylation.values.min()
        bmax = self.methylation.values.max()
        if 0.0 <= bmin and bmax <= 1.0:
            self.methylation = np.log2(
                self.methylation / (1.0 - self.methylation + 1e-8)
            )

        # z-score all modalities
        for attr in ['gene_expr', 'methylation', 'pathway_acts', 'immune_frac']:
            df = getattr(self, attr)
            scaler = StandardScaler()
            normed = pd.DataFrame(
                scaler.fit_transform(df),
                index=df.index, columns=df.columns
            )
            setattr(self, attr, normed)

        # align samples across all four modalities
        common = (
            self.gene_expr.index
            .intersection(self.methylation.index)
            .intersection(self.pathway_acts.index)
            .intersection(self.immune_frac.index)
            .intersection(self.labels_df.index)
        )

        if len(common) == 0:
            raise ValueError("No common samples found across modalities. Check sample IDs.")

        self.gene_expr    = self.gene_expr.loc[common]
        self.methylation  = self.methylation.loc[common]
        self.pathway_acts = self.pathway_acts.loc[common]
        self.immune_frac  = self.immune_frac.loc[common]
        self.labels_df    = self.labels_df.loc[common]
        self.sample_ids   = list(common)

        print(f"aligned samples: {len(common)}")
        print(f"  gene expr: {self.gene_expr.shape}")
        print(f"  methylation: {self.methylation.shape}")
        print(f"  pathway: {self.pathway_acts.shape}")
        print(f"  immune: {self.immune_frac.shape}")

    def get_label(self, sample_id):
        return torch.tensor(int(self.labels_df.loc[sample_id, 'label']), dtype=torch.long)

    def get_stage_token(self, sample_id):
        stage = self.labels_df.loc[sample_id, 'stage']
        if isinstance(stage, str):
            return self.STAGE_TOKENS.get(stage, 1)
        return int(stage)

    def get_progressor_label(self, sample_id):
        if self.progressor_labels is None:
            return None
        return self.progressor_labels.get(sample_id, None)

    def create_hetero_graph(self, sample_id):
        data = HeteroData()

        data['gene'].x        = torch.tensor(
            self.gene_expr.loc[sample_id].values.astype(np.float32)
        ).unsqueeze(1)
        data['methylation'].x = torch.tensor(
            self.methylation.loc[sample_id].values.astype(np.float32)
        ).unsqueeze(1)
        data['pathway'].x     = torch.tensor(
            self.pathway_acts.loc[sample_id].values.astype(np.float32)
        ).unsqueeze(1)
        data['immune'].x      = torch.tensor(
            self.immune_frac.loc[sample_id].values.astype(np.float32)
        ).unsqueeze(1)

        data.stage_token = self.get_stage_token(sample_id)
        data = self._create_edges(data, sample_id)

        return data

    def _create_edges(self, data, sample_id):
        if not self._edge_cache:
            self._load_edge_indices()

        edge_map = {
            ('gene', 'interacts', 'gene'):                          'gene_gene',
            ('gene', 'belongs_to', 'pathway'):                      'gene_pathway',
            ('methylation', 'regulates', 'gene'):                   'meth_gene',
            ('gene', 'drives', 'immune'):                           'gene_immune',
            ('methylation', 'epigenetically_regulates', 'pathway'): 'meth_pathway',
        }

        for rel, key in edge_map.items():
            if key in self._edge_cache:
                data[rel].edge_index = self._edge_cache[key]

        # dynamic pathway-immune edges based on correlation
        pw_imm = self._compute_pathway_immune_edges(
            self.pathway_acts.loc[sample_id].values,
            self.immune_frac.loc[sample_id].values
        )
        if pw_imm is not None:
            data['pathway', 'activates', 'immune'].edge_index = pw_imm

        return data

    def _load_edge_indices(self):
        import os
        files = {
            'gene_gene':    'edges/ppi_edges.pt',
            'gene_pathway': 'edges/gene_pathway_edges.pt',
            'meth_gene':    'edges/meth_gene_edges.pt',
            'gene_immune':  'edges/gene_immune_edges.pt',
            'meth_pathway': 'edges/meth_pathway_edges.pt',
        }
        for key, path in files.items():
            if os.path.exists(path):
                self._edge_cache[key] = torch.load(path)
            else:
                print(f"edge file not found: {path} — run build_edge_indices.py first")

    def _compute_pathway_immune_edges(self, pathway_vals, immune_vals, threshold=0.5):
        import os
        corr_path = 'edges/pathway_immune_corr_mask.pt'
        if os.path.exists(corr_path):
            mask = torch.load(corr_path)
            src, dst = mask.nonzero(as_tuple=True)
            return torch.stack([src, dst], dim=0)
        return None
