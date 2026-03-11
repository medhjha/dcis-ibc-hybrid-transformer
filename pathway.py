import pandas as pd
import os


def load_gmt(path):
    """Parse .gmt file into {pathway_name: [gene_list]}."""
    pathways = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            pathways[parts[0]] = parts[2:]
    return pathways


def filter_relevant(pathways):
    """Keep pathways relevant to DCIS-IBC progression."""
    keywords = [
        'ECM', 'FOCAL_ADHESION', 'PI3K', 'AKT', 'TP53', 'P53',
        'TGF', 'TGFB', 'COMPLEMENT', 'COAGULATION',
        'PD', 'PDL1', 'CHECKPOINT', 'IMMUNE', 'CYTOKINE',
        'EMT', 'EPITHELIAL_MESENCHYMAL', 'INFLAMMATORY',
        'IL6', 'JAK', 'STAT', 'TNF', 'NFKB',
        'CELL_CYCLE', 'E2F', 'MYC', 'PROLIFERATION',
        'DNA_REPAIR', 'MISMATCH', 'HOMOLOGOUS',
        'APOPTOSIS', 'ANGIOGENESIS', 'HYPOXIA',
        'NOTCH', 'WNT', 'HEDGEHOG', 'MAPK', 'RAS',
        'ESTROGEN', 'ANDROGEN', 'ERBB2', 'HER2',
    ]
    return {
        name: genes for name, genes in pathways.items()
        if any(kw in name.upper() for kw in keywords)
    }


def build_pathway_database(kegg_gmt_path, hallmarks_gmt_path=None,
                            output_path='data/pathway_db.csv', filter_dcis=True):
    """
    Build pathway gene-set database from KEGG and optionally MSigDB Hallmarks.
    Download GMT files from https://www.gsea-msigdb.org/gsea/msigdb/
    """
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    pathways = load_gmt(kegg_gmt_path)
    print(f"KEGG pathways: {len(pathways)}")

    if hallmarks_gmt_path and os.path.exists(hallmarks_gmt_path):
        hallmarks = load_gmt(hallmarks_gmt_path)
        print(f"Hallmarks: {len(hallmarks)}")
        pathways.update(hallmarks)

    if filter_dcis:
        pathways = filter_relevant(pathways)
        print(f"after filter: {len(pathways)} pathways")

    rows = [
        {'pathway': name, 'gene_symbol': gene}
        for name, genes in pathways.items()
        for gene in genes
    ]
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)

    print(f"saved to {output_path}")
    print(f"  {df['pathway'].nunique()} pathways, {df['gene_symbol'].nunique()} genes")

    return df


if __name__ == "__main__":
    build_pathway_database(
        kegg_gmt_path      = 'c2.cp.kegg.v2023.1.Hs.symbols.gmt',
        hallmarks_gmt_path = 'h.all.v2023.1.Hs.symbols.gmt',
        output_path        = 'data/pathway_db.csv'
    )
