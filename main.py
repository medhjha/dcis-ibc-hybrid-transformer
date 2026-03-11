import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

from CancerDataset import DCISDataset
from HybridCancerModel import HybridDCISModel, ContrastiveLoss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gene_expr',   required=True)
    p.add_argument('--methylation', required=True)
    p.add_argument('--pathway',     required=True)
    p.add_argument('--immune',      required=True)
    p.add_argument('--labels',      required=True)
    p.add_argument('--progressor',  default=None)
    p.add_argument('--output_dir',  default='results/')
    p.add_argument('--n_folds',     type=int, default=5)
    p.add_argument('--epochs',      type=int, default=50)
    p.add_argument('--hidden_dim',  type=int, default=128)
    p.add_argument('--lr',          type=float, default=1e-3)
    p.add_argument('--weight_decay',type=float, default=1e-4)
    p.add_argument('--dropout',     type=float, default=0.3)
    p.add_argument('--patience',    type=int, default=10)
    p.add_argument('--seed',        type=int, default=42)
    return p.parse_args()


def train_epoch(model, data_list, labels, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for data, label in zip(data_list, labels):
        data  = data.to(device)
        label = torch.tensor([label], dtype=torch.long, device=device)

        optimizer.zero_grad()
        logits, z, _ = model(data, stage_token=data.stage_token)
        loss, _, _   = criterion(logits.unsqueeze(0), z.unsqueeze(0), label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(data_list)


def evaluate(model, data_list, labels, device):
    model.eval()
    probs, preds = [], []
    with torch.no_grad():
        for data in data_list:
            data         = data.to(device)
            logits, _, _ = model(data, stage_token=data.stage_token)
            prob         = torch.softmax(logits, dim=-1).cpu().numpy()
            probs.append(prob)
            preds.append(prob.argmax())

    return np.array(probs), np.array(preds)


def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    print("loading dataset...")
    dataset = DCISDataset(
        gene_expr_path  = args.gene_expr,
        methylation_path= args.methylation,
        pathway_path    = args.pathway,
        immune_path     = args.immune,
        label_path      = args.labels,
        progressor_path = args.progressor
    )

    sample_ids = dataset.sample_ids
    labels     = np.array([dataset.get_label(s).item() for s in sample_ids])

    # fit wavelet processor on all data before cross-validation
    # PSO runs once here, not per fold
    print("fitting wavelet processor...")
    meth_matrix = dataset.methylation.values
    dataset.wavelet.fit(meth_matrix, labels)

    # build graph for each sample
    print("building graphs...")
    graphs = [dataset.create_hetero_graph(s) for s in sample_ids]

    # infer dimensions from first graph
    gene_dim    = graphs[0]['gene'].x.shape[0]
    meth_dim    = graphs[0]['methylation'].x.shape[0]
    pathway_dim = graphs[0]['pathway'].x.shape[0]
    immune_dim  = graphs[0]['immune'].x.shape[0]

    print(f"dims — gene:{gene_dim} meth:{meth_dim} pathway:{pathway_dim} immune:{immune_dim}")

    # 5-fold stratified cross-validation
    skf    = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    fold_aucs = []
    all_probs = np.zeros((len(labels), 4))

    for fold, (train_idx, val_idx) in enumerate(skf.split(graphs, labels)):
        print(f"\nfold {fold+1}/{args.n_folds}")

        train_graphs = [graphs[i] for i in train_idx]
        val_graphs   = [graphs[i] for i in val_idx]
        train_labels = labels[train_idx]
        val_labels   = labels[val_idx]

        model = HybridDCISModel(
            gene_dim=gene_dim, meth_dim=meth_dim,
            pathway_dim=pathway_dim, immune_dim=immune_dim,
            hidden_dim=args.hidden_dim, dropout=args.dropout
        ).to(device)

        criterion = ContrastiveLoss(lambda_cls=0.6)
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_auc      = 0
        patience_ctr  = 0
        best_state    = None

        for epoch in range(args.epochs):
            train_loss = train_epoch(model, train_graphs, train_labels,
                                      optimizer, criterion, device)
            probs, _   = evaluate(model, val_graphs, val_labels, device)

            # binary AUC: IBC (class 2) vs rest
            try:
                auc = roc_auc_score(
                    (val_labels == 2).astype(int),
                    probs[:, 2]
                )
            except ValueError:
                auc = 0.5

            scheduler.step()

            if auc > best_auc:
                best_auc     = auc
                best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_ctr = 0
            else:
                patience_ctr += 1

            if patience_ctr >= args.patience:
                print(f"  early stop at epoch {epoch+1}")
                break

            if (epoch + 1) % 10 == 0:
                print(f"  epoch {epoch+1} | loss {train_loss:.4f} | val AUC {auc:.4f}")

        # score val fold with best model
        model.load_state_dict(best_state)
        model.to(device)
        val_probs, _ = evaluate(model, val_graphs, val_labels, device)
        all_probs[val_idx] = val_probs

        fold_aucs.append(best_auc)
        print(f"  fold {fold+1} best AUC: {best_auc:.4f}")

        # save fold model
        torch.save(best_state, os.path.join(args.output_dir, f'model_fold{fold+1}.pt'))

    print(f"\nCV AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")

    # save scores for DCIS samples (used for invasive-like subgroup identification)
    import pandas as pd
    results_df = pd.DataFrame({
        'sample_id':     sample_ids,
        'true_label':    labels,
        'ibc_logit':     all_probs[:, 2],
        'invasive_score': (all_probs[:, 2] - all_probs[:, 2].min()) /
                          (all_probs[:, 2].max() - all_probs[:, 2].min())
    })
    results_df.to_csv(os.path.join(args.output_dir, 'dcis_invasive_scores.csv'), index=False)
    print(f"scores saved to {args.output_dir}/dcis_invasive_scores.csv")


if __name__ == '__main__':
    main()
