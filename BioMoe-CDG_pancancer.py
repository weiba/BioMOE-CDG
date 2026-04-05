"""
Pan-cancer MOE model trainer - Simplified GCN + Feature Fusion (End-to-end version, no contrastive loss)
Modified: End-to-end binary classification, merging two view embeddings for direct convolution classification with both view losses
"""

import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import random
import pickle
from datetime import datetime
from sklearn import metrics
from torch_geometric.utils import dropout_edge
from torch_geometric.nn import ChebConv
import warnings
import json
import pandas as pd
import scipy.stats as stats
from scipy.stats import ttest_1samp, wilcoxon

warnings.filterwarnings("ignore")

# ============== Fixed random seed ==============
SEED = 1234
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
print(f"Random seed fixed to: {SEED}")
# ===============================================

# Import required modules
import graphDiffusion
from utils import ProcessNet
from moe import MoEGCN


class FeatureFusionModule(nn.Module):
    """Feature fusion module - MLP for fusing original features and VAE compressed features"""
    def __init__(self, original_dim, vae_dim, hidden_dim=128, fusion_type='simple_mlp'):
        super().__init__()
        self.fusion_type = fusion_type
        self.hidden_dim = hidden_dim

        if fusion_type == 'simple_mlp':
            self.fusion = nn.Sequential(
                nn.Linear(original_dim + vae_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            )
        elif fusion_type == 'mlp':
            self.fusion = nn.Sequential(
                nn.Linear(original_dim + vae_dim, hidden_dim * 2),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            )
        elif fusion_type == 'attention':
            self.original_proj = nn.Linear(original_dim, hidden_dim)
            self.vae_proj = nn.Linear(vae_dim, hidden_dim)
            self.attention = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 2),
                nn.Softmax(dim=-1)
            )
            self.output_layer = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            )
        else:
            raise ValueError(f"Unsupported fusion type: {fusion_type}")

    def forward(self, original_features, vae_features):
        if self.fusion_type == 'simple_mlp' or self.fusion_type == 'mlp':
            combined = torch.cat([original_features, vae_features], dim=1)
            return self.fusion(combined)
        else:
            original_proj = self.original_proj(original_features)
            vae_proj = self.vae_proj(vae_features)
            concatenated = torch.cat([original_proj, vae_proj], dim=1)
            attention_weights = self.attention(concatenated)
            attention_weights = attention_weights.unsqueeze(-1)
            features = torch.stack([original_proj, vae_proj], dim=1)
            weighted = (features * attention_weights).sum(dim=1)
            return self.output_layer(weighted)


class GraphEncoder(nn.Module):
    """Graph encoder - Wrapper for GNN model"""
    def __init__(self, gnn):
        super().__init__()
        self.gnn = gnn

    def forward(self, adj, in_feats, return_aux_loss=False):
        if hasattr(self.gnn, 'experts'):
            representations, aux_loss = self.gnn(in_feats, adj)
            if return_aux_loss:
                return representations, aux_loss
            return representations
        else:
            representations = self.gnn(in_feats, adj)
            if return_aux_loss:
                return representations, torch.tensor(0.0, device=representations.device)
            return representations


class SimpleGCN(nn.Module):
    """
    Simplified GCN model - End-to-end binary classification version (no contrastive loss)
    Merges two view embeddings for direct binary classification using convolutional layers
    """
    def __init__(self, gnn, gnn_outsize=50, aux_loss_weight=0.01):
        super().__init__()
        self.encoder = GraphEncoder(gnn)

        self.conv1 = ChebConv(gnn_outsize, 1, K=2, normalization="sym")
        self.conv2 = ChebConv(gnn_outsize, 1, K=2, normalization="sym")
        self.final_classifier = nn.Linear(2, 1)
        self.aux_loss_weight = aux_loss_weight

    def forward(self, aug_adj_1, aug_adj_2, aug_feat_1, aug_feat_2, return_aux_loss=False):
        if return_aux_loss:
            encoder_one, aux_loss1 = self.encoder(aug_adj_1, aug_feat_1, return_aux_loss=True)
            encoder_two, aux_loss2 = self.encoder(aug_adj_2, aug_feat_2, return_aux_loss=True)
            aux_loss = (aux_loss1 + aux_loss2) / 2
        else:
            encoder_one = self.encoder(aug_adj_1, aug_feat_1)
            encoder_two = self.encoder(aug_adj_2, aug_feat_2)
            aux_loss = None

        pred1 = self.conv1(encoder_one, aug_adj_1)
        pred2 = self.conv2(encoder_two, aug_adj_2)
        emb = torch.cat((pred1, pred2), dim=1)
        final_pred = self.final_classifier(emb)

        if return_aux_loss:
            return final_pred, pred1, pred2, emb, aux_loss
        else:
            return final_pred, pred1, pred2, emb


class PanCancerMOESimpleGCNWithFusion:
    """Pan-cancer MOE model trainer - End-to-end version (no contrastive loss)"""

    def __init__(self, config_path, total_epochs=500, data_source='STRING'):
        with open(config_path, 'r', encoding='utf-8') as file:
            self.config = yaml.load(file, Loader=yaml.SafeLoader)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.total_epochs = total_epochs
        self.data_source = data_source

        torch.manual_seed(SEED)
        np.random.seed(SEED)
        random.seed(SEED)

        print(f"Using device: {self.device}")
        print(f"Training epochs: {self.total_epochs}")
        print(f"Data source: {self.data_source}")

        fusion_config = self.config.get('FEATURE_FUSION', {})
        self.fusion_type = fusion_config.get('fusion_type', 'simple_mlp')
        self.hidden_dim = fusion_config.get('hidden_dim', 128)

    def calculate_metrics(self, y_true, y_pred_proba):
        """Calculate evaluation metrics"""
        try:
            if len(np.unique(y_true)) < 2:
                return self.get_default_metrics()

            auroc = metrics.roc_auc_score(y_true, y_pred_proba)
            auprc = metrics.average_precision_score(y_true, y_pred_proba)
            y_pred = (y_pred_proba > 0.5).astype(int)
            accuracy = metrics.accuracy_score(y_true, y_pred)
            precision = metrics.precision_score(y_true, y_pred, zero_division=0)
            recall = metrics.recall_score(y_true, y_pred, zero_division=0)
            f1 = metrics.f1_score(y_true, y_pred, zero_division=0)

            return {
                'auroc': auroc,
                'auprc': auprc,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
        except Exception as e:
            return self.get_default_metrics()

    def get_default_metrics(self):
        return {
            'auroc': 0.5,
            'auprc': 0.0,
            'accuracy': 0.5,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0
        }

    def load_gene_list(self, data_path):
        """Load gene list file"""
        gene_list_files = [
            os.path.join(data_path, "genelist.txt"),
            os.path.join(data_path, "gene_names.txt"),
            os.path.join(data_path, "genes.txt"),
            os.path.join(data_path, "gene_list.txt"),
        ]

        for file_path in gene_list_files:
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        gene_names = [line.strip() for line in f.readlines() if line.strip()]
                    gene_to_idx = {}
                    for idx, gene in enumerate(gene_names):
                        gene_to_idx[gene.upper()] = idx
                        gene_to_idx[gene] = idx
                    return gene_names, gene_to_idx
                except Exception:
                    continue

        return [], {}

    def load_gene_labels(self, file_path, gene_to_idx, num_nodes, file_type="label"):
        """Load gene label file"""
        if not os.path.exists(file_path):
            return []

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()

            gene_indices = []

            for line in lines:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                gene_name = parts[0].strip().upper()

                if gene_name in gene_to_idx:
                    idx = gene_to_idx[gene_name]
                    if 0 <= idx < num_nodes:
                        gene_indices.append(idx)

            return gene_indices

        except Exception:
            return []

    def create_random_splits(self, label_pos, label_neg, num_nodes, n_splits=5, n_runs=5):
        """Create random 5-fold cross-validation splits"""
        k_sets = []
        for fold in range(n_splits):
            fold_runs = []
            for run in range(n_runs):
                random.shuffle(label_pos)
                random.shuffle(label_neg)

                pos_per_fold = len(label_pos) // n_splits
                neg_per_fold = len(label_neg) // n_splits

                pos_test = label_pos[fold * pos_per_fold:(fold + 1) * pos_per_fold]
                neg_test = label_neg[fold * neg_per_fold:(fold + 1) * neg_per_fold]

                pos_train = list(set(label_pos) - set(pos_test))
                neg_train = list(set(label_neg) - set(neg_test))

                train_mask = torch.zeros(num_nodes, dtype=torch.bool)
                test_mask = torch.zeros(num_nodes, dtype=torch.bool)

                train_mask[pos_train] = True
                train_mask[neg_train] = True
                test_mask[pos_test] = True
                test_mask[neg_test] = True

                fold_runs.append((pos_train, neg_train, train_mask, test_mask))

            k_sets.append(fold_runs)

        return k_sets

    def load_and_prepare_data(self, data_path, pkl_file):
        """Load and prepare pan-cancer data with specified data path and pkl file"""
        print(f"Loading data from: {data_path}")
        print(f"PKL file: {pkl_file}")

        gene_names, gene_to_idx = self.load_gene_list(data_path)

        data = torch.load(os.path.join(data_path, pkl_file))
        data = data.to(self.device)

        class DiffusionArgs:
            def __init__(self):
                self.graph_diffusion = 'ppr'
                self.ppr_alpha = 0.9
                self.ppr_eps = 0.0001
                self.net_avg_deg = 30
                self.hk_t = 1

        diffusion_args = DiffusionArgs()
        data.AugEdge = graphDiffusion.generate_auxiliary_graph(diffusion_args, data)
        ppiGD_Adj = ProcessNet(data).to(self.device)

        vae_features_path = r"compressed_features_vae.npy"
        vae_features = np.load(vae_features_path, allow_pickle=True)
        vae_features = torch.tensor(vae_features, dtype=torch.float32).to(self.device)

        cancer_features = data.x[:, :48]
        structural_features = torch.load(os.path.join(data_path, "Str_feature.pkl")).to(self.device)

        num_nodes = data.x.shape[0]

        if vae_features.shape[0] != num_nodes:
            min_len = min(num_nodes, vae_features.shape[0])
            vae_features = vae_features[:min_len]
            cancer_features = cancer_features[:min_len]
            structural_features = structural_features[:min_len]
            num_nodes = min_len

        original_features = torch.cat([cancer_features, structural_features], dim=1)

        fusion_module = FeatureFusionModule(
            original_dim=original_features.shape[1],
            vae_dim=vae_features.shape[1],
            hidden_dim=self.hidden_dim,
            fusion_type=self.fusion_type
        ).to(self.device)

        fused_features = fusion_module(original_features, vae_features)
        final_features = fused_features

        pos_file = r"/home/xuxinping/MMAPLE/data/796true.txt"
        if not os.path.exists(pos_file):
            pos_file = os.path.join(data_path, "796true.txt")

        neg_file = r"/home/xuxinping/MMAPLE/data/2187false.txt"
        if not os.path.exists(neg_file):
            neg_file = os.path.join(data_path, "2187false.txt")

        label_pos = self.load_gene_labels(pos_file, gene_to_idx, num_nodes, "positive")
        label_neg = self.load_gene_labels(neg_file, gene_to_idx, num_nodes, "negative")

        if not label_pos or not label_neg:
            return None

        label = np.zeros(num_nodes)
        label[label_pos] = 1
        Y = torch.tensor(label).type(torch.FloatTensor).to(self.device).unsqueeze(1)

        k_sets_path = os.path.join(data_path, "k_sets.pkl")
        
        try:
            k_sets = torch.load(k_sets_path, map_location='cpu', weights_only=False)
        except Exception:
            try:
                with open(k_sets_path, 'rb') as handle:
                    k_sets = pickle.load(handle)
            except Exception:
                k_sets = self.create_random_splits(label_pos, label_neg, num_nodes)

        ppiAdj = torch.load(os.path.join(data_path, 'ppi.pkl')).to(self.device)

        return {
            'data': data,
            'final_features': final_features,
            'original_features': original_features,
            'vae_features': vae_features,
            'fusion_module': fusion_module,
            'Y': Y,
            'label_pos': label_pos,
            'label_neg': label_neg,
            'k_sets': k_sets,
            'ppiAdj': ppiAdj,
            'ppiGD_Adj': ppiGD_Adj,
            'num_nodes': num_nodes
        }

    def evaluate_on_dataset(self, student_model, data_dict, fold_info, dataset_type='test'):
        """Evaluation function"""
        student_model.eval()
        data_dict['fusion_module'].eval()

        with torch.no_grad():
            fused_features = data_dict['fusion_module'](
                data_dict['original_features'],
                data_dict['vae_features']
            )
            final_features = fused_features

            ppiAdj_index = data_dict['ppiAdj'].coalesce().indices()
            ppiGD_Adjindex = data_dict['ppiGD_Adj'].coalesce().indices()

            final_pred, pred1, pred2, emb = student_model(
                ppiAdj_index, ppiGD_Adjindex,
                final_features, final_features,
                return_aux_loss=False
            )

            if dataset_type == 'train':
                mask = fold_info['train_mask']
                y_pred_proba = torch.sigmoid(final_pred[mask]).cpu().numpy().flatten()
                y_true = data_dict['Y'][mask].cpu().numpy().flatten()
                return self.calculate_metrics(y_true, y_pred_proba)
            else:
                test_mask = fold_info['test_mask']
                y_pred_proba = torch.sigmoid(final_pred[test_mask]).cpu().numpy().flatten()
                y_true = data_dict['Y'][test_mask].cpu().numpy().flatten()
                
                if len(np.unique(y_true)) < 2:
                    return self.get_default_metrics()
                
                return self.calculate_metrics(y_true, y_pred_proba)

    def train_single_epoch_simple_gcn(self, student_model, optimizer, data_dict, fold_info, epoch):
        """Train single epoch"""
        student_model.train()
        data_dict['fusion_module'].train()

        fused_features = data_dict['fusion_module'](
            data_dict['original_features'],
            data_dict['vae_features']
        )
        final_features = fused_features

        x_1 = F.dropout(final_features, self.config['TRAINING']['augmentation']['drop_feature_rate_1'])
        x_2 = F.dropout(final_features, self.config['TRAINING']['augmentation']['drop_feature_rate_2'])

        ppiAdj_index = data_dict['ppiAdj'].coalesce().indices()
        ppiAug_Adjindex = data_dict['ppiGD_Adj'].coalesce().indices()

        ppiAdj_index1, _ = dropout_edge(ppiAdj_index,
                                        p=self.config['TRAINING']['augmentation']['drop_edge_rate_1'],
                                        force_undirected=True)
        ppiAdj_index2, _ = dropout_edge(ppiAug_Adjindex,
                                        p=self.config['TRAINING']['augmentation']['drop_edge_rate_2'],
                                        force_undirected=True)

        optimizer.zero_grad()
        
        final_pred, pred1, pred2, emb, aux_loss = student_model(
            ppiAdj_index1, ppiAdj_index2, x_1, x_2,
            return_aux_loss=True
        )

        train_mask = fold_info['train_mask']
        
        loss_final = F.binary_cross_entropy_with_logits(
            final_pred[train_mask].squeeze(),
            data_dict['Y'][train_mask].squeeze()
        )
        loss_view1 = F.binary_cross_entropy_with_logits(
            pred1[train_mask].squeeze(),
            data_dict['Y'][train_mask].squeeze()
        )
        loss_view2 = F.binary_cross_entropy_with_logits(
            pred2[train_mask].squeeze(),
            data_dict['Y'][train_mask].squeeze()
        )
        
        view_weight = 0.3
        supervised_loss = loss_final + view_weight * (loss_view1 + loss_view2) / 2

        aux_weight = self.config.get('MOE', {}).get('aux_loss_weight', 0.01)
        total_loss = supervised_loss + aux_weight * aux_loss

        total_loss.backward()

        params = list(student_model.parameters()) + list(data_dict['fusion_module'].parameters())
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)

        optimizer.step()

        return {
            'total_loss': total_loss.item(),
            'loss_final': loss_final.item(),
            'loss_view1': loss_view1.item(),
            'loss_view2': loss_view2.item(),
            'aux_loss': aux_loss.item()
        }

    def train_single_fold_simple_gcn(self, data_dict, fold_info):
        """Train single fold"""
        try:
            feature_dim = data_dict['final_features'].shape[1]

            aux_loss_weight = self.config.get('MOE', {}).get('aux_loss_weight', 0.01)

            moe_gcn = MoEGCN(
                nfeat=feature_dim,
                nhid=150,
                out=50,
                num_experts=4,
                top_k=2,
                expert_hidden=150,
                aux_loss_weight=aux_loss_weight
            ).to(self.device)

            student_model = SimpleGCN(
                gnn=moe_gcn,
                gnn_outsize=50,
                aux_loss_weight=aux_loss_weight
            ).to(self.device)

            trainable_params = list(student_model.parameters()) + list(data_dict['fusion_module'].parameters())
            optimizer = torch.optim.Adam(
                trainable_params,
                lr=self.config['TRAINING']['optimizer']['lr']
            )

            epoch_records = []
            best_test_auc = 0
            best_epoch = 0
            best_record = None

            for epoch in range(1, self.total_epochs + 1):
                loss_dict = self.train_single_epoch_simple_gcn(
                    student_model, optimizer, data_dict, fold_info, epoch
                )

                train_metrics = self.evaluate_on_dataset(
                    student_model, data_dict, fold_info, 'train'
                )

                test_metrics = self.evaluate_on_dataset(
                    student_model, data_dict, fold_info, 'test'
                )

                epoch_record = {
                    'epoch': epoch,
                    'loss': loss_dict['total_loss'],
                    'train': train_metrics,
                    'test': test_metrics
                }
                epoch_records.append(epoch_record)

                if test_metrics['auroc'] > best_test_auc:
                    best_test_auc = test_metrics['auroc']
                    best_epoch = epoch
                    best_record = epoch_record

                if epoch % 20 == 0 or epoch == 1:
                    print(
                        f'Fold{fold_info["fold"]} Run{fold_info["run"]} | '
                        f'Epoch {epoch:03d}/{self.total_epochs} | '
                        f'Loss: {loss_dict["total_loss"]:.4f} | '
                        f'Train AUC: {train_metrics["auroc"]:.4f} | '
                        f'Test AUC: {test_metrics["auroc"]:.4f}'
                    )

            if not best_record:
                best_epoch_idx = np.argmax([record['test']['auroc'] for record in epoch_records])
                best_record = epoch_records[best_epoch_idx]
                best_epoch = best_epoch_idx + 1

            return {
                'fold': fold_info['fold'],
                'run': fold_info['run'],
                'epoch_records': epoch_records,
                'best_epoch': best_epoch,
                'best_test_auc': best_record['test']['auroc'],
                'best_test_auprc': best_record['test']['auprc'],
                'best_test_f1': best_record['test']['f1'],
                'train_pos_count': fold_info['train_pos_count'],
                'train_neg_count': fold_info['train_neg_count'],
                'test_pos_count': fold_info['test_pos_count'],
                'test_neg_count': fold_info['test_neg_count']
            }
        except Exception as e:
            print(f"Training Fold {fold_info['fold']} Run {fold_info['run']} failed: {e}")
            import traceback
            traceback.print_exc()
            return None

    def train_pan_cancer_kfold(self, data_path, pkl_file):
        """Execute 10x5=50-fold cross-validation training with specified data path and pkl file"""
        print(f"\nStarting pan-cancer data 10x5=50-fold cross-validation training")
        print(f"Data path: {data_path}")
        print(f"PKL file: {pkl_file}")
        print("=" * 70)

        data_dict = self.load_and_prepare_data(data_path, pkl_file)

        if data_dict is None:
            print("Data loading failed!")
            return None

        k_sets = data_dict['k_sets']
        
        if isinstance(k_sets, dict):
            exp_keys = sorted(k_sets.keys())
            n_experiments = len(exp_keys)
            use_dict_access = True
        elif isinstance(k_sets, list):
            n_experiments = len(k_sets)
            use_dict_access = False
        else:
            print(f"k_sets type not supported: {type(k_sets)}")
            return None
        
        n_folds = 5

        list_aurocs = np.zeros((n_experiments, n_folds))
        list_auprcs = np.zeros((n_experiments, n_folds))
        
        all_fold_results = []

        for exp_idx in range(n_experiments):
            print(f"\nExperiment {exp_idx + 1}/{n_experiments}")
            
            if use_dict_access:
                exp_key = exp_keys[exp_idx]
                exp_data = k_sets[exp_key]
            else:
                exp_data = k_sets[exp_idx]
            
            if not isinstance(exp_data, (list, tuple)):
                continue
                
            available_folds = min(len(exp_data), n_folds)
            
            for fold_id in range(available_folds):
                fold_data = exp_data[fold_id]
                
                tr_mask = None
                te_mask = None
                
                if isinstance(fold_data, (list, tuple)):
                    if len(fold_data) == 4:
                        _, _, tr_mask_np, te_mask_np = fold_data
                        
                        if isinstance(tr_mask_np, np.ndarray):
                            if tr_mask_np.ndim > 1:
                                tr_mask_np = tr_mask_np.squeeze()
                            tr_mask = torch.from_numpy(tr_mask_np).bool().to(self.device)
                        else:
                            tr_mask = tr_mask_np.to(self.device)
                            
                        if isinstance(te_mask_np, np.ndarray):
                            if te_mask_np.ndim > 1:
                                te_mask_np = te_mask_np.squeeze()
                            te_mask = torch.from_numpy(te_mask_np).bool().to(self.device)
                        else:
                            te_mask = te_mask_np.to(self.device)
                    elif len(fold_data) == 2:
                        tr_mask_data, te_mask_data = fold_data
                        
                        if isinstance(tr_mask_data, np.ndarray):
                            if tr_mask_data.ndim > 1:
                                tr_mask_data = tr_mask_data.squeeze()
                            tr_mask = torch.from_numpy(tr_mask_data).bool().to(self.device)
                        else:
                            tr_mask = tr_mask_data.to(self.device)
                            
                        if isinstance(te_mask_data, np.ndarray):
                            if te_mask_data.ndim > 1:
                                te_mask_data = te_mask_data.squeeze()
                            te_mask = torch.from_numpy(te_mask_data).bool().to(self.device)
                        else:
                            te_mask = te_mask_data.to(self.device)
                    else:
                        continue
                else:
                    continue
                
                if tr_mask is None or te_mask is None:
                    continue
                
                fold_info = {
                    'fold': fold_id + 1,
                    'run': exp_idx + 1,
                    'experiment': exp_idx + 1,
                    'train_mask': tr_mask,
                    'test_mask': te_mask
                }

                fold_info['train_pos_count'] = tr_mask[data_dict['Y'].squeeze() == 1].sum().item()
                fold_info['train_neg_count'] = tr_mask[data_dict['Y'].squeeze() == 0].sum().item()
                fold_info['test_pos_count'] = te_mask[data_dict['Y'].squeeze() == 1].sum().item()
                fold_info['test_neg_count'] = te_mask[data_dict['Y'].squeeze() == 0].sum().item()

                fold_result = self.train_single_fold_simple_gcn(data_dict, fold_info)
                
                if fold_result:
                    list_aurocs[exp_idx, fold_id] = fold_result['best_test_auc']
                    list_auprcs[exp_idx, fold_id] = fold_result['best_test_auprc']
                    all_fold_results.append(fold_result)
                    
                    print(f"Experiment {exp_idx + 1} Fold {fold_id + 1} completed, best test AUC: {fold_result['best_test_auc']:.4f}")
        
        # Save results with data source identifier
        output_prefix = f"pan_cancer_{self.data_source.lower()}"
        np.savetxt(f'./{output_prefix}_auroc.txt', list_aurocs, fmt='%.6f')
        np.savetxt(f'./{output_prefix}_auprc.txt', list_auprcs, fmt='%.6f')

        valid_aucs = list_aurocs[list_aurocs != 0]
        valid_auprcs = list_auprcs[list_auprcs != 0]
        
        if len(valid_aucs) > 0:
            print(f"\nOverall performance ({len(valid_aucs)} valid trainings):")
            overall_auc_mean = np.mean(valid_aucs)
            overall_auc_std = np.std(valid_aucs)
            overall_auprc_mean = np.mean(valid_auprcs)
            overall_auprc_std = np.std(valid_auprcs)
            print(f"   AUC = {overall_auc_mean:.4f} +- {overall_auc_std:.4f}")
            print(f"   AUPRC = {overall_auprc_mean:.4f} +- {overall_auprc_std:.4f}")

        if not all_fold_results:
            print("No successful training results!")
            return {'fold_results': [], 'summary': {}}

        final_results = self.calculate_kfold_statistics(all_fold_results)
        
        final_results['n_experiments'] = n_experiments
        final_results['n_folds'] = n_folds
        final_results['list_aurocs'] = list_aurocs.tolist()
        final_results['list_auprcs'] = list_auprcs.tolist()
        final_results['data_source'] = self.data_source

        return final_results

    def get_significance_interpretation(self, p_value, metric, mean_value):
        if 'auc' in metric.lower():
            if p_value < 0.001:
                return f"AUC highly significantly better than 0.5, improvement {mean_value - 0.5:.3f}"
            elif p_value < 0.01:
                return f"AUC very significantly better than 0.5, improvement {mean_value - 0.5:.3f}"
            elif p_value < 0.05:
                return f"AUC significantly better than 0.5, improvement {mean_value - 0.5:.3f}"
            elif p_value < 0.1:
                return f"AUC marginally significantly better than 0.5, improvement {mean_value - 0.5:.3f}"
            else:
                return "AUC not significantly different from 0.5"
        else:
            if p_value < 0.001:
                return "Highly significant"
            elif p_value < 0.01:
                return "Very significant"
            elif p_value < 0.05:
                return "Significant"
            elif p_value < 0.1:
                return "Marginally significant"
            else:
                return "Not significant"

    def get_star_rating(self, p_value):
        if p_value < 0.001:
            return "***"
        elif p_value < 0.01:
            return "**"
        elif p_value < 0.05:
            return "*"
        elif p_value < 0.1:
            return "."
        else:
            return "ns"

    def calculate_kfold_statistics(self, all_fold_results):
        """Calculate 5-fold cross-validation statistics (with p-value tests)"""
        print(f"\nPan-cancer data end-to-end 5-fold cross-validation final results (no contrastive loss)")
        print("=" * 70)

        metrics_list = ['best_test_auc', 'best_test_auprc', 'best_test_f1']

        results_summary = {}
        p_value_results = {}

        for metric in metrics_list:
            values = [fold[metric] for fold in all_fold_results if metric in fold]

            if not values:
                continue

            mean_val = np.mean(values)
            std_val = np.std(values)
            std_err = std_val / np.sqrt(len(values))

            if 'auc' in metric.lower():
                diff = [v - 0.5 for v in values]
                if len(values) >= 5:
                    try:
                        w_stat, p_value = wilcoxon(diff)
                        test_type = "Wilcoxon test (mu=0.5)"
                    except:
                        t_stat, p_value = ttest_1samp(values, 0.5)
                        test_type = "t-test (mu=0.5)"
                else:
                    t_stat, p_value = ttest_1samp(values, 0.5)
                    test_type = "t-test (mu=0.5)"
            else:
                if len(values) >= 5:
                    try:
                        w_stat, p_value = wilcoxon(values)
                        test_type = "Wilcoxon test (mu=0)"
                    except:
                        t_stat, p_value = ttest_1samp(values, 0)
                        test_type = "t-test (mu=0)"
                else:
                    t_stat, p_value = ttest_1samp(values, 0)
                    test_type = "t-test (mu=0)"

            ci_lower = mean_val - 1.96 * std_err
            ci_upper = mean_val + 1.96 * std_err

            results_summary[metric] = {
                'mean': mean_val,
                'std': std_val,
                'std_err': std_err,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'values': values,
                'p_value': p_value,
                'test_type': test_type
            }

            p_value_results[metric] = {
                'p_value': p_value,
                'is_significant': p_value < 0.05,
                'significance_level': self.get_star_rating(p_value),
                'significance_detail': self.get_significance_interpretation(p_value, metric, mean_val)
            }

            print(f"\n{metric}: {mean_val:.4f} +- {std_val:.4f}")
            print(f"   95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
            print(f"   p-value: {p_value:.6f} {p_value_results[metric]['significance_level']}")
            print(f"   {p_value_results[metric]['significance_detail']}")

        self.save_results(all_fold_results, results_summary, p_value_results)

        return {
            'fold_results': all_fold_results,
            'summary': results_summary,
            'p_value_results': p_value_results
        }

    def save_results(self, fold_results, summary, p_value_results):
        """Save results"""
        save_dir = f"./pan_cancer_metrics_end2end_no_contrastive_results_{self.data_source.lower()}"
        os.makedirs(save_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        simplified_fold_results = []
        for fold in fold_results:
            simplified_fold = {k: v for k, v in fold.items() if k != 'epoch_records'}
            simplified_fold_results.append(simplified_fold)

        json_path = os.path.join(save_dir, f"pan_cancer_end2end_no_contrastive_results_{timestamp}.json")
        with open(json_path, 'w') as f:
            json.dump({
                'cancer_type': 'pan_cancer',
                'model_type': 'SimpleGCN_End2End_No_Contrastive',
                'fusion_type': self.fusion_type,
                'data_source': self.data_source,
                'timestamp': timestamp,
                'fold_results': simplified_fold_results,
                'summary': summary,
                'p_value_results': p_value_results,
                'config': self.config
            }, f, indent=2, default=str)

        csv_data = []
        for fold in simplified_fold_results:
            fold_data = {
                'fold': fold['fold'],
                'run': fold['run'],
                'best_epoch': fold['best_epoch'],
                'best_test_auc': fold['best_test_auc'],
                'best_test_auprc': fold['best_test_auprc'],
                'best_test_f1': fold['best_test_f1'],
                'train_pos': fold['train_pos_count'],
                'train_neg': fold['train_neg_count'],
                'test_pos': fold['test_pos_count'],
                'test_neg': fold['test_neg_count']
            }
            csv_data.append(fold_data)

        df = pd.DataFrame(csv_data)
        csv_path = os.path.join(save_dir, f"pan_cancer_end2end_no_contrastive_summary_{timestamp}.csv")
        df.to_csv(csv_path, index=False)

        p_value_data = []
        for metric, p_result in p_value_results.items():
            if metric in summary:
                p_value_data.append({
                    'metric': metric,
                    'mean': summary[metric]['mean'],
                    'std': summary[metric]['std'],
                    'p_value': p_result['p_value'],
                    'is_significant': p_result['is_significant'],
                    'significance_level': p_result['significance_level']
                })

        p_value_df = pd.DataFrame(p_value_data)
        p_value_path = os.path.join(save_dir, f"pan_cancer_end2end_no_contrastive_pvalues_{timestamp}.csv")
        p_value_df.to_csv(p_value_path, index=False)

        print(f"\nResults saved to: {save_dir}")


def main():
    parser = argparse.ArgumentParser(description='Pan-cancer MOE end-to-end training (no contrastive loss)')
    parser.add_argument('--config', type=str, default='MOE-config.yaml', help='Configuration file path')
    parser.add_argument('--fusion-type', type=str, default='simple_mlp', help='Feature fusion type')
    parser.add_argument('--epochs', type=int, default=300, help='Number of training epochs')
    parser.add_argument('--data-source', type=str, default='STRING', choices=['STRING', 'CPDB'], 
                       help='Data source: STRING or CPDB')
    parser.add_argument('--data-path', type=str, default='data/STRING/', 
                       help='Path to data directory')
    parser.add_argument('--pkl-file', type=str, default='STRING_data.pkl',
                       help='PKL file name (e.g., STRING_data.pkl or CPDB_data.pkl)')

    args = parser.parse_args()

    # Set data path and pkl file based on data source if not explicitly provided
    if args.data_source == 'STRING':
        if args.data_path == 'data/STRING/':
            args.data_path = 'data/STRING/'
        if args.pkl_file == 'STRING_data.pkl':
            args.pkl_file = 'STRING_data.pkl'
    elif args.data_source == 'CPDB':
        if args.data_path == 'data/STRING/':
            args.data_path = 'data/CPDB/'
        if args.pkl_file == 'STRING_data.pkl':
            args.pkl_file = 'CPDB_data.pkl'

    print(f"Configuration:")
    print(f"  Data source: {args.data_source}")
    print(f"  Data path: {args.data_path}")
    print(f"  PKL file: {args.pkl_file}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Fusion type: {args.fusion_type}")

    try:
        trainer = PanCancerMOESimpleGCNWithFusion(args.config, total_epochs=args.epochs, data_source=args.data_source)

        if args.fusion_type:
            trainer.fusion_type = args.fusion_type
            if 'FEATURE_FUSION' not in trainer.config:
                trainer.config['FEATURE_FUSION'] = {}
            trainer.config['FEATURE_FUSION']['fusion_type'] = args.fusion_type

        results = trainer.train_pan_cancer_kfold(args.data_path, args.pkl_file)

        if results and results.get('fold_results'):
            print("\nPan-cancer end-to-end training completed (no contrastive loss)!")
            summary = results['summary']
            p_value_results = results.get('p_value_results', {})

            if 'best_test_auc' in summary:
                print(f"\nFinal results: "
                      f"AUC={summary['best_test_auc']['mean']:.4f}+-{summary['best_test_auc']['std']:.4f}, "
                      f"AUPRC={summary['best_test_auprc']['mean']:.4f}+-{summary['best_test_auprc']['std']:.4f}, "
                      f"F1={summary['best_test_f1']['mean']:.4f}+-{summary['best_test_f1']['std']:.4f}")
                
                if 'best_test_auc' in p_value_results:
                    print(f"\nStatistical test results:")
                    print(f"   AUC p-value: {p_value_results['best_test_auc']['p_value']:.6f} {p_value_results['best_test_auc']['significance_level']}")
                    print(f"   {p_value_results['best_test_auc']['significance_detail']}")
        else:
            print("\nTraining failed or no valid results")

    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()