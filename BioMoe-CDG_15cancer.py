# 500epoch-simple-gcn-end2end-no-contrastive.py
"""
MOE model 5-fold cross-validation trainer - Simplified GCN (End-to-end version, no contrastive loss)
Replace DGCL with simple convolutional network of the same structure
Use two independent ChebConv layers, using final loss + view loss + load balancing
"""

import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import glob
import random
from datetime import datetime
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from torch_geometric.utils import dropout_edge
from torch_geometric.nn import ChebConv
import warnings
import json
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.stats import ttest_rel, ttest_ind, ttest_1samp

warnings.filterwarnings("ignore")

# Import required modules
import graphDiffusion
from utils import ProcessNet
from moe import MoEGCN  # Still use MoEGCN as base encoder

# Set font for matplotlib
import matplotlib.pyplot as plt
import matplotlib
# Try to set font
try:
    # Windows system
    #matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']   
    # Linux system
    matplotlib.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK SC'] 
    matplotlib.rcParams['axes.unicode_minus'] = False
    print("Chinese font set successfully")
except Exception as e:
    print(f"Warning: Chinese font setting failed, using default font: {e}")


class GraphEncoder(nn.Module):
    """Graph encoder - Wrapper for GNN model, supports returning aux_loss"""
    def __init__(self, gnn):
        super().__init__()
        self.gnn = gnn

    def forward(self, adj, in_feats, return_aux_loss=False):
        # Handle MOE model output (returns two values) and regular GCN output (returns one value)
        if hasattr(self.gnn, 'experts'):  # MOE model
            representations, aux_loss = self.gnn(in_feats, adj)
            if return_aux_loss:
                return representations, aux_loss
            return representations
        else:  # Regular GCN
            representations = self.gnn(in_feats, adj)
            if return_aux_loss:
                return representations, torch.tensor(0.0, device=representations.device)
            return representations


class SimpleGCN(nn.Module):
    """
    Simplified GCN model - End-to-end version (no contrastive loss)
    Uses two independent ChebConv layers, uses final loss + view loss + load balancing
    """
    def __init__(self, gnn, gnn_outsize=50, aux_loss_weight=0.01):
        super().__init__()
        # Encoder (using the passed GNN, can be MoEGCN)
        self.encoder = GraphEncoder(gnn)
        
        # Two independent ChebConv layers for generating predictions from two views
        self.conv1 = ChebConv(gnn_outsize, 1, K=2, normalization="sym")
        self.conv2 = ChebConv(gnn_outsize, 1, K=2, normalization="sym")
        
        # Final classifier after merging two view embeddings
        self.final_classifier = nn.Linear(2, 1)
        
        # Load balancing loss weight
        self.aux_loss_weight = aux_loss_weight
        
        print(f"Simplified GCN initialization (End-to-end version, no contrastive loss):")
        print(f"   - Encoder output dimension: {gnn_outsize}")
        print(f"   - Using two independent ChebConv layers for prediction")
        print(f"   - Added final classifier: Linear(2, 1)")
        print(f"   - Load balancing loss weight: {aux_loss_weight}")
        
    def forward(self, aug_adj_1, aug_adj_2, aug_feat_1, aug_feat_2, return_aux_loss=False):
        """
        Forward pass
        Returns: final_pred, pred1, pred2, emb, (aux_loss if return_aux_loss)
        """
        if return_aux_loss:
            # Use encoder to generate node representations, also get aux_loss
            encoder_one, aux_loss1 = self.encoder(aug_adj_1, aug_feat_1, return_aux_loss=True)
            encoder_two, aux_loss2 = self.encoder(aug_adj_2, aug_feat_2, return_aux_loss=True)

            # Average aux_loss from both views
            aux_loss = (aux_loss1 + aux_loss2) / 2
        else:
            # Use encoder to generate node representations (ignore aux_loss)
            encoder_one = self.encoder(aug_adj_1, aug_feat_1)
            encoder_two = self.encoder(aug_adj_2, aug_feat_2)
            aux_loss = None

        # Generate predictions through two independent convolutional layers
        pred1 = self.conv1(encoder_one, aug_adj_1)  # [n, 1]
        pred2 = self.conv2(encoder_two, aug_adj_2)  # [n, 1]

        # Concatenate predictions from both views
        emb = torch.cat((pred1, pred2), dim=1)  # [n, 2]
        
        # Get final prediction through final classifier
        final_pred = self.final_classifier(emb)  # [n, 1]

        if return_aux_loss:
            return final_pred, pred1, pred2, emb, aux_loss
        else:
            return final_pred, pred1, pred2, emb


class FeatureFusionModule(nn.Module):
    """Feature fusion module - MLP for fusing original features and VAE compressed features"""
    def __init__(self, original_dim, vae_dim, hidden_dim=128, fusion_type='simple_mlp'):
        super().__init__()
        self.fusion_type = fusion_type
        self.hidden_dim = hidden_dim

        if fusion_type == 'simple_mlp':
            # Simple MLP fusion: concatenate then reduce dimension
            self.fusion = nn.Sequential(
                nn.Linear(original_dim + vae_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            )
        elif fusion_type == 'mlp':
            # Deep MLP fusion
            self.fusion = nn.Sequential(
                nn.Linear(original_dim + vae_dim, hidden_dim * 2),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            )
        elif fusion_type == 'attention':
            # Attention fusion
            self.original_proj = nn.Linear(original_dim, hidden_dim)
            self.vae_proj = nn.Linear(vae_dim, hidden_dim)

            # Attention weight calculation
            self.attention = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 2),
                nn.Softmax(dim=-1)
            )

            # Output layer
            self.output_layer = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            )
        else:
            raise ValueError(f"Unsupported fusion type: {fusion_type}")

        print(f"Feature fusion module initialization:")
        print(f"  Original feature dimension: {original_dim}")
        print(f"  VAE feature dimension: {vae_dim}")
        print(f"  Fused dimension: {hidden_dim}")
        print(f"  Fusion type: {fusion_type}")

    def forward(self, original_features, vae_features):
        """Forward pass"""
        if self.fusion_type == 'simple_mlp' or self.fusion_type == 'mlp':
            # Concatenate features and pass through MLP
            combined = torch.cat([original_features, vae_features], dim=1)
            return self.fusion(combined)
        else:  # attention
            # Project to same dimension separately
            original_proj = self.original_proj(original_features)
            vae_proj = self.vae_proj(vae_features)

            # Calculate attention weights
            concatenated = torch.cat([original_proj, vae_proj], dim=1)
            attention_weights = self.attention(concatenated)

            # Weighted sum
            attention_weights = attention_weights.unsqueeze(-1)
            features = torch.stack([original_proj, vae_proj], dim=1)
            weighted = (features * attention_weights).sum(dim=1)

            return self.output_layer(weighted)


class MOEKFoldTrainerSimpleGCN:
    """
    MOE model 5-fold cross-validation trainer - Simplified GCN (End-to-end version, no contrastive loss)
    Uses SimpleGCN instead of DGCL, uses final loss + view loss + load balancing
    Fixed training epochs, records all metrics and plots charts
    """

    def __init__(self, config_path, total_epochs=500, data_source='CPDB'):
        with open(config_path, 'r', encoding='utf-8') as file:
            self.config = yaml.load(file, Loader=yaml.SafeLoader)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.total_epochs = total_epochs
        self.data_source = data_source

        # Set random seed
        torch.manual_seed(self.config['COMMON']['seed'])
        np.random.seed(self.config['COMMON']['seed'])
        random.seed(self.config['COMMON']['seed'])

        print(f"Using device: {self.device}")
        print(f"Simplified GCN trainer configuration loaded (End-to-end version, no contrastive loss)")
        print(f"Training mode: End-to-end, using final loss + view loss + load balancing")
        print(f"View loss weight: 0.3")
        print(f"Training epochs: {self.total_epochs}")
        print(f"Data source: {self.data_source}")

        # Get fusion configuration
        fusion_config = self.config.get('FEATURE_FUSION', {})
        self.fusion_type = fusion_config.get('fusion_type', 'simple_mlp')
        self.hidden_dim = fusion_config.get('hidden_dim', 128)
        print(f"Feature fusion: {self.fusion_type}, hidden dimension: {self.hidden_dim}")

    def load_and_prepare_data(self, cancer_type, data_path, pkl_file):
        """Load and prepare data with specified data path and pkl file"""
        print(f"Loading data from: {data_path}")
        print(f"PKL file: {pkl_file}")

        # Load base data
        data = torch.load(os.path.join(data_path, pkl_file))
        print(f"data.x original dimension: {data.x.shape}")

        # Generate diffusion graph
        print("Generating graph diffusion...")
        
        # Move data to CPU for graph diffusion calculation
        data_cpu = data.cpu()
        
        class DiffusionArgs:
            def __init__(self):
                self.graph_diffusion = 'ppr'
                self.ppr_alpha = 0.9
                self.ppr_eps = 0.0001
                self.net_avg_deg = 30
                self.hk_t = 1

        diffusion_args = DiffusionArgs()
        
        # Calculate graph diffusion on CPU
        data_cpu.AugEdge = graphDiffusion.generate_auxiliary_graph(diffusion_args, data_cpu)
        ppiGD_Adj_cpu = ProcessNet(data_cpu)
        
        # Move results back to GPU if available
        data = data.to(self.device)
        ppiGD_Adj = ppiGD_Adj_cpu.to(self.device)

        # Load labels
        path = os.path.join(data_path, "Specific cancer/")
        Y, label_pos, label_neg = self.load_label_single(path, cancer_type, data.x.shape[0])

        # ============== Feature processing: Using feature fusion module ==============
        # 1. Load original features
        cancer_indices = self.config['CANCER_INDICES'][cancer_type]
        print(f"Cancer indices: {cancer_indices}")
        print(f"Number of cancer indices: {len(cancer_indices)}")

        escafeature = data.x[:, cancer_indices]
        print(f"escafeature dimension: {escafeature.shape}")

        dataz = torch.load(os.path.join(data_path, "Str_feature.pkl")).to(self.device)
        print(f"Str_feature dimension: {dataz.shape}")

        original_features = torch.cat((escafeature, dataz), 1)
        print(f"Original features after concatenation: {original_features.shape}")

        # 2. Load VAE compressed features
        print("Loading VAE compressed features...")
        vae_features_path = r"compressed_features_vae.npy"
        vae_features = np.load(vae_features_path, allow_pickle=True)
        vae_features = torch.tensor(vae_features, dtype=torch.float32).to(self.device)
        print(f"VAE feature dimension: {vae_features.shape}")

        # 3. Check dimension match
        if vae_features.shape[0] != original_features.shape[0]:
            print(f"Warning: Feature count mismatch!")
            print(f"  Original features: {original_features.shape[0]} genes")
            print(f"  VAE features: {vae_features.shape[0]} genes")
            min_len = min(original_features.shape[0], vae_features.shape[0])
            original_features = original_features[:min_len]
            vae_features = vae_features[:min_len]
            print(f"  Adjusted to: {min_len} genes")

        # 4. Create feature fusion module
        print("Creating feature fusion module...")
        fusion_module = FeatureFusionModule(
            original_dim=original_features.shape[1],
            vae_dim=vae_features.shape[1],
            hidden_dim=self.hidden_dim,
            fusion_type=self.fusion_type
        ).to(self.device)

        # 5. Fuse features
        print("Fusing original features and VAE features...")
        fused_features = fusion_module(original_features, vae_features)
        print(f"Fused feature dimension: {fused_features.shape}")

        # 6. Use fused features directly as final features
        print("Using fused features directly as final features...")
        final_features = fused_features
        print(f"Final feature dimension: {final_features.shape}")

        # ============== End of feature processing ==============

        # Prepare adjacency matrices
        ppiAdj = torch.load(os.path.join(data_path, 'ppi.pkl')).to(self.device)
        ppiAdj_self = torch.load(os.path.join(data_path, 'ppi_selfloop.pkl')).to(self.device)

        return {
            'data': data,
            'Y': Y,
            'label_pos': label_pos,
            'label_neg': label_neg,
            'final_features': final_features,
            'original_features': original_features,
            'vae_features': vae_features,
            'fusion_module': fusion_module,
            'ppiAdj': ppiAdj,
            'ppiGD_Adj': ppiGD_Adj
        }

    def load_label_single(self, path, cancer_type, num_nodes):
        """Load specific cancer labels"""
        label = np.loadtxt(os.path.join(path, f"label_file-P-{cancer_type}.txt"))
        Y = torch.tensor(label).type(torch.FloatTensor).to(self.device).unsqueeze(1)

        label_pos = np.loadtxt(os.path.join(path, f"pos-{cancer_type}.txt"), dtype=int)
        label_neg = np.loadtxt(os.path.join(path, "neg.txt"), dtype=int)

        # Filter out indices out of range
        max_index = num_nodes - 1
        label_pos = [idx for idx in label_pos if 0 <= idx <= max_index]
        label_neg = [idx for idx in label_neg if 0 <= idx <= max_index]

        print(f"   - Valid positive samples: {len(label_pos)}")
        print(f"   - Valid negative samples: {len(label_neg)}")

        return Y, label_pos, label_neg

    def sample_division_single(self, label_pos, label_neg, l, l1, l2, i):
        """Sample division method"""
        pos_test = label_pos[i * l1:(i + 1) * l1]
        pos_train = list(set(label_pos) - set(pos_test))

        neg_test = label_neg[i * l2:(i + 1) * l2]
        neg_train = list(set(label_neg) - set(neg_test))

        # Create masks
        indexs1 = [False] * l
        indexs2 = [False] * l

        for j in range(len(pos_train)):
            indexs1[pos_train[j]] = True
        for j in range(len(neg_train)):
            indexs1[neg_train[j]] = True

        for j in range(len(pos_test)):
            indexs2[pos_test[j]] = True
        for j in range(len(neg_test)):
            indexs2[neg_test[j]] = True

        tr_mask = torch.from_numpy(np.array(indexs1))
        te_mask = torch.from_numpy(np.array(indexs2))

        return {
            'fold': i + 1,
            'train_pos': pos_train,
            'train_neg': neg_train,
            'test_pos': pos_test,
            'test_neg': neg_test,
            'train_mask': tr_mask.to(self.device),
            'test_mask': te_mask.to(self.device),
            'train_pos_count': len(pos_train),
            'train_neg_count': len(neg_train),
            'test_pos_count': len(pos_test),
            'test_neg_count': len(neg_test)
        }

    def create_kfold_splits_specific(self, label_pos, label_neg, Y, n_splits=5):
        """Create 5-fold cross-validation splits"""
        print(f"Creating specific cancer 5-fold cross-validation splits")

        # Randomly shuffle positive and negative samples
        random.seed(self.config['COMMON']['seed'])
        shuffled_pos = label_pos.copy()
        shuffled_neg = label_neg.copy()
        random.shuffle(shuffled_pos)
        random.shuffle(shuffled_neg)

        n_pos = len(shuffled_pos)
        n_neg = len(shuffled_neg)

        # Calculate number of samples per fold
        l = Y.shape[0]  # Number of genes
        l1 = n_pos // n_splits  # Positive samples per fold
        l2 = n_neg // n_splits  # Negative samples per fold

        print(f"   - Total positive samples: {n_pos}, {l1} per fold")
        print(f"   - Total negative samples: {n_neg}, {l2} per fold")

        fold_splits = []

        for i in range(n_splits):
            fold_info = self.sample_division_single(
                shuffled_pos, shuffled_neg, l, l1, l2, i
            )

            fold_splits.append(fold_info)

            print(f"   Fold {i + 1}:")
            print(f"     - Training set: {fold_info['train_pos_count'] + fold_info['train_neg_count']} samples"
                  f"({fold_info['train_pos_count']} positive/{fold_info['train_neg_count']} negative)")
            print(f"     - Test set: {fold_info['test_pos_count'] + fold_info['test_neg_count']} samples"
                  f"({fold_info['test_pos_count']} positive/{fold_info['test_neg_count']} negative)")

        return fold_splits

    def train_single_cancer_kfold(self, cancer_type, data_path, pkl_file):
        """Execute 5-fold cross-validation training for a single cancer type"""
        print(f"\nStarting {cancer_type.upper()} specific cancer 5-fold cross-validation training (Simplified GCN + End-to-end, no contrastive loss)")
        print("=" * 70)
        print(f"Feature fusion type: {self.fusion_type}")

        # Load data
        data_dict = self.load_and_prepare_data(cancer_type, data_path, pkl_file)

        # Create 5-fold splits
        fold_splits = self.create_kfold_splits_specific(
            data_dict['label_pos'],
            data_dict['label_neg'],
            data_dict['Y']
        )

        all_fold_results = []

        for fold_info in fold_splits:
            print(f"\nTraining Fold {fold_info['fold']}/5")
            print("-" * 50)

            # Train single fold
            fold_result = self.train_single_fold_simple_gcn(
                cancer_type, data_dict, fold_info
            )

            all_fold_results.append(fold_result)
            print(f"Fold {fold_info['fold']} completed")

        # Calculate overall statistics
        final_results = self.calculate_kfold_statistics(cancer_type, all_fold_results)

        return final_results

    def train_single_fold_simple_gcn(self, cancer_type, data_dict, fold_info):
        """Train single fold - Simplified GCN + End-to-end"""
        # Initialize student model
        from moe import MoEGCN

        # Get feature dimension
        feature_dim = data_dict['final_features'].shape[1]
        print(f"Input feature dimension: {feature_dim}")

        # Get load balancing loss weight
        aux_loss_weight = self.config.get('MOE', {}).get('aux_loss_weight', 0.01)

        # Student model (MOE) - using fused feature dimension
        moe_gcn = MoEGCN(
            nfeat=feature_dim,
            nhid=150,
            out=50,
            num_experts=6,
            top_k=3,
            expert_hidden=150,
            aux_loss_weight=aux_loss_weight
        ).to(self.device)

        # Use simplified GCN (end-to-end version, no contrastive loss)
        student_model = SimpleGCN(
            gnn=moe_gcn,
            gnn_outsize=50,
            aux_loss_weight=aux_loss_weight
        ).to(self.device)

        print(f"Training settings: Fixed {self.total_epochs} epochs")
        print(f"Loss function: Final loss + view loss (weight 0.3) + load balancing loss (weight {aux_loss_weight})")

        # Optimizer - optimize both fusion module and main model
        trainable_params = list(student_model.parameters())

        # If fusion module exists, also add its parameters to optimizer
        if 'fusion_module' in data_dict:
            trainable_params.extend(list(data_dict['fusion_module'].parameters()))
            print(f"Also optimizing fusion module parameters")

        optimizer = torch.optim.Adam(
            trainable_params,
            lr=self.config['TRAINING']['optimizer']['lr']
        )

        # Record all epoch information
        epoch_records = []

        for epoch in range(1, self.total_epochs + 1):
            # Train one epoch
            loss_dict = self.train_single_epoch_simple_gcn(
                student_model, optimizer, data_dict, fold_info, epoch
            )

            # Evaluate training set
            train_metrics = self.evaluate_on_dataset(
                student_model, data_dict, fold_info, 'train'
            )

            # Evaluate test set
            test_metrics = self.evaluate_on_dataset(
                student_model, data_dict, fold_info, 'test'
            )

            # Record all metrics for current epoch
            epoch_record = {
                'epoch': epoch,
                'total_loss': loss_dict['total_loss'],
                'loss_final': loss_dict['loss_final'],
                'loss_view1': loss_dict['loss_view1'],
                'loss_view2': loss_dict['loss_view2'],
                'aux_loss': loss_dict['aux_loss'],
                'train_auc': train_metrics['auroc'],
                'train_auprc': train_metrics['auprc'],
                'train_accuracy': train_metrics['accuracy'],
                'train_precision': train_metrics['precision'],
                'train_recall': train_metrics['recall'],
                'train_f1': train_metrics['f1'],
                'test_auc': test_metrics['auroc'],
                'test_auprc': test_metrics['auprc'],
                'test_accuracy': test_metrics['accuracy'],
                'test_precision': test_metrics['precision'],
                'test_recall': test_metrics['recall'],
                'test_f1': test_metrics['f1']
            }
            epoch_records.append(epoch_record)

            # Output every 20 epochs
            if epoch % 20 == 0 or epoch == 1 or epoch == self.total_epochs:
                print(
                    f'{cancer_type.upper()} Fold{fold_info["fold"]} | Epoch {epoch:03d}/{self.total_epochs} | '
                    f'Loss: {loss_dict["total_loss"]:.4f} '
                    f'(Final: {loss_dict["loss_final"]:.4f}, '
                    f'Views: {(loss_dict["loss_view1"]+loss_dict["loss_view2"])/2:.4f}, '
                    f'Aux: {loss_dict["aux_loss"]:.4f}) | '
                    f'Train AUC: {train_metrics["auroc"]:.4f} | '
                    f'Test AUC: {test_metrics["auroc"]:.4f}'
                )

        # Find epoch with best test AUC
        best_epoch_idx = np.argmax([record['test_auc'] for record in epoch_records])
        best_record = epoch_records[best_epoch_idx]

        return {
            'fold': fold_info['fold'],
            'epoch_records': epoch_records,
            'best_epoch': best_epoch_idx + 1,
            'best_train_auc': best_record['train_auc'],
            'best_train_auprc': best_record['train_auprc'],
            'best_test_auc': best_record['test_auc'],
            'best_test_auprc': best_record['test_auprc'],
            'best_test_accuracy': best_record['test_accuracy'],
            'best_test_precision': best_record['test_precision'],
            'best_test_recall': best_record['test_recall'],
            'best_test_f1': best_record['test_f1'],
            'final_train_auc': epoch_records[-1]['train_auc'],
            'final_train_auprc': epoch_records[-1]['train_auprc'],
            'final_test_auc': epoch_records[-1]['test_auc'],
            'final_test_auprc': epoch_records[-1]['test_auprc'],
            'final_test_accuracy': epoch_records[-1]['test_accuracy'],
            'final_test_precision': epoch_records[-1]['test_precision'],
            'final_test_recall': epoch_records[-1]['test_recall'],
            'final_test_f1': epoch_records[-1]['test_f1'],
            'train_pos_count': fold_info['train_pos_count'],
            'train_neg_count': fold_info['train_neg_count'],
            'test_pos_count': fold_info['test_pos_count'],
            'test_neg_count': fold_info['test_neg_count'],
            'feature_dim': feature_dim,
            'fusion_type': self.fusion_type
        }

    def train_single_epoch_simple_gcn(self, student_model, optimizer, data_dict, fold_info, epoch):
        """
        Train single epoch - End-to-end version (no contrastive loss)
        Uses final loss + view loss + load balancing
        """
        student_model.train()

        # Ensure fusion module is also in training mode
        if 'fusion_module' in data_dict:
            data_dict['fusion_module'].train()

        # Recalculate fused features
        if 'fusion_module' in data_dict and 'original_features' in data_dict and 'vae_features' in data_dict:
            final_features = data_dict['fusion_module'](
                data_dict['original_features'],
                data_dict['vae_features']
            )
        else:
            final_features = data_dict['final_features']

        # Data augmentation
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

        # Forward pass - get all outputs
        optimizer.zero_grad()
        final_pred, pred1, pred2, emb, aux_loss = student_model(
            ppiAdj_index1, ppiAdj_index2, x_1, x_2,
            return_aux_loss=True
        )

        train_mask = fold_info['train_mask']
        
        # 1. Final prediction loss
        loss_final = F.binary_cross_entropy_with_logits(
            final_pred[train_mask].squeeze(),
            data_dict['Y'][train_mask].squeeze()
        )
        
        # 2. View 1 loss
        loss_view1 = F.binary_cross_entropy_with_logits(
            pred1[train_mask].squeeze(),
            data_dict['Y'][train_mask].squeeze()
        )
        
        # 3. View 2 loss
        loss_view2 = F.binary_cross_entropy_with_logits(
            pred2[train_mask].squeeze(),
            data_dict['Y'][train_mask].squeeze()
        )
        
        # Combine supervised loss (view loss weight 0.3)
        view_weight = 0.3
        supervised_loss = loss_final + view_weight * (loss_view1 + loss_view2) / 2

        # 4. Load balancing loss
        aux_weight = self.config.get('MOE', {}).get('aux_loss_weight', 0.01)
        total_loss = supervised_loss + aux_weight * aux_loss

        # Backward pass
        total_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=1.0)

        # If fusion module exists, also clip its gradients
        if 'fusion_module' in data_dict:
            torch.nn.utils.clip_grad_norm_(data_dict['fusion_module'].parameters(), max_norm=1.0)

        optimizer.step()

        # Return loss information
        return {
            'total_loss': total_loss.item(),
            'loss_final': loss_final.item(),
            'loss_view1': loss_view1.item(),
            'loss_view2': loss_view2.item(),
            'aux_loss': aux_loss.item(),
            'epoch': epoch
        }

    def evaluate_on_dataset(self, student_model, data_dict, fold_info, dataset_type='test'):
        """Evaluate model on specified dataset - using final prediction"""
        student_model.eval()

        # Ensure fusion module is also in evaluation mode
        if 'fusion_module' in data_dict:
            data_dict['fusion_module'].eval()

        with torch.no_grad():
            # Recalculate fused features
            if 'fusion_module' in data_dict and 'original_features' in data_dict and 'vae_features' in data_dict:
                final_features = data_dict['fusion_module'](
                    data_dict['original_features'],
                    data_dict['vae_features']
                )
            else:
                final_features = data_dict['final_features']

            ppiAdj_index = data_dict['ppiAdj'].coalesce().indices()
            ppiGD_Adjindex = data_dict['ppiGD_Adj'].coalesce().indices()

            # Get model predictions
            final_pred, pred1, pred2, emb = student_model(
                ppiAdj_index, ppiGD_Adjindex,
                final_features, final_features,
                return_aux_loss=False
            )

            # Use final_pred for evaluation
            if dataset_type == 'train':
                mask = fold_info['train_mask']
                y_pred_proba = torch.sigmoid(final_pred[mask]).cpu().numpy().flatten()
                y_true = data_dict['Y'][mask].cpu().numpy().flatten()
            else:  # 'test'
                mask = fold_info['test_mask']
                y_pred_proba = torch.sigmoid(final_pred[mask]).cpu().numpy().flatten()
                y_true = data_dict['Y'][mask].cpu().numpy().flatten()

            if len(np.unique(y_true)) < 2:
                return {
                    'auroc': 0.5, 'auprc': 0.0, 'accuracy': 0.5, 'precision': 0.0,
                    'recall': 0.0, 'f1': 0.0
                }

            try:
                auroc = metrics.roc_auc_score(y_true, y_pred_proba)
                precision, recall, _ = metrics.precision_recall_curve(y_true, y_pred_proba)
                auprc = metrics.auc(recall, precision)
                y_pred = (y_pred_proba > 0.5).astype(int)

                accuracy = metrics.accuracy_score(y_true, y_pred)
                precision_score = metrics.precision_score(y_true, y_pred, zero_division=0)
                recall_score = metrics.recall_score(y_true, y_pred, zero_division=0)
                f1 = metrics.f1_score(y_true, y_pred, zero_division=0)

                return {
                    'auroc': auroc,
                    'auprc': auprc,
                    'accuracy': accuracy,
                    'precision': precision_score,
                    'recall': recall_score,
                    'f1': f1
                }
            except Exception as e:
                print(f"Warning: {dataset_type} set evaluation failed: {e}")
                return {
                    'auroc': 0.5, 'auprc': 0.0, 'accuracy': 0.5, 'precision': 0.0,
                    'recall': 0.0, 'f1': 0.0
                }

    def get_significance_interpretation(self, p_value, metric, mean_value):
        """Get significance interpretation"""
        if metric.startswith('test_auc'):
            if p_value < 0.001:
                return f"AUC highly significantly better than random (0.5), improvement {mean_value - 0.5:.3f}"
            elif p_value < 0.01:
                return f"AUC very significantly better than random (0.5), improvement {mean_value - 0.5:.3f}"
            elif p_value < 0.05:
                return f"AUC significantly better than random (0.5), improvement {mean_value - 0.5:.3f}"
            elif p_value < 0.1:
                return f"AUC marginally significantly better than random (0.5), improvement {mean_value - 0.5:.3f}"
            else:
                return "AUC not significantly different from random"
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
        """Get star rating"""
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

    def calculate_kfold_statistics(self, cancer_type, all_fold_results):
        """Calculate 5-fold cross-validation statistics"""
        print(f"\n{cancer_type.upper()} 5-fold cross-validation final results (End-to-end, no contrastive loss, {self.fusion_type} fusion)")
        print("=" * 70)

        # Extract best test metrics
        metrics_list = ['best_test_auc', 'best_test_auprc', 'best_test_accuracy',
                        'best_test_precision', 'best_test_recall', 'best_test_f1',
                        'final_test_auc', 'final_test_auprc', 'final_test_accuracy',
                        'final_test_precision', 'final_test_recall', 'final_test_f1']

        results_summary = {}

        # Store p-value test results
        p_value_results = {}

        for metric in metrics_list:
            values = [fold[metric] for fold in all_fold_results]
            mean_val = np.mean(values)
            std_val = np.std(values)

            # Perform p-value test
            if metric.startswith('test_auc'):
                # For AUC, random performance is 0.5
                t_stat, p_value = ttest_1samp(values, 0.5)
                test_type = "One-sample t-test (mu=0.5)"
            elif metric.startswith('test_accuracy'):
                # For accuracy, random performance may vary by class distribution, using 0.5 as baseline
                t_stat, p_value = ttest_1samp(values, 0.5)
                test_type = "One-sample t-test (mu=0.5)"
            else:
                # For other metrics, check if significantly greater than 0
                t_stat, p_value = ttest_1samp(values, 0)
                test_type = "One-sample t-test (mu=0)"

            # Shapiro-Wilk normality test
            if len(values) >= 3:
                shapiro_stat, shapiro_p = stats.shapiro(values)
                normality = "Normal distribution" if shapiro_p > 0.05 else "Non-normal distribution"
            else:
                shapiro_stat, shapiro_p = None, None
                normality = "Insufficient samples"

            # Store results
            results_summary[metric] = {
                'mean': mean_val,
                'std': std_val,
                'values': values,
                't_statistic': t_stat,
                'p_value': p_value,
                'test_type': test_type,
                'normality': normality,
                'shapiro_p': shapiro_p
            }

            # Store p-value results separately
            p_value_results[metric] = {
                't_statistic': t_stat,
                'p_value': p_value,
                'is_significant': p_value < 0.05,
                'significance_level': self.get_star_rating(p_value),
                'significance_detail': self.get_significance_interpretation(p_value, metric, mean_val)
            }

            # Output to console
            print(f"\n{metric}: {mean_val:.4f} +- {std_val:.4f}")
            print(f"   Per-fold results: {[f'{v:.4f}' for v in values]}")
            print(f"   Statistical test: {test_type}")
            print(f"   t-statistic: {t_stat:.4f}, p-value: {p_value:.6f}")
            print(
                f"   Significance: {p_value_results[metric]['significance_level']} ({p_value_results[metric]['significance_detail']})")
            print(f"   Normality test: {normality}" + (f" (Shapiro p={shapiro_p:.4f})" if shapiro_p is not None else ""))

        # Print feature dimension information
        if 'feature_dim' in all_fold_results[0]:
            feature_dim = all_fold_results[0]['feature_dim']
            print(f"\nFeature dimension: {feature_dim}")

        # Save detailed results
        self.save_kfold_results(cancer_type, all_fold_results, results_summary, p_value_results)

        return {
            'cancer_type': cancer_type,
            'fold_results': all_fold_results,
            'summary': results_summary,
            'p_value_results': p_value_results,
            'fusion_type': self.fusion_type
        }

    def save_kfold_results(self, cancer_type, fold_results, summary, p_value_results):
        """Save 5-fold cross-validation results"""
        save_dir = f"./kfold_results_simple_gcn_{self.fusion_type}_end2end_no_contrastive_{self.data_source.lower()}"
        os.makedirs(save_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save detailed results (simplified, not saving all epoch records)
        simplified_fold_results = []
        for fold in fold_results:
            simplified_fold = {k: v for k, v in fold.items() if k != 'epoch_records'}
            simplified_fold_results.append(simplified_fold)

        detailed_results = {
            'cancer_type': cancer_type,
            'timestamp': timestamp,
            'fusion_type': self.fusion_type,
            'data_source': self.data_source,
            'model_type': 'SimpleGCN_End2End_No_Contrastive',
            'fold_results': simplified_fold_results,
            'summary': summary,
            'p_value_results': p_value_results,
            'config': self.config
        }

        detailed_path = os.path.join(save_dir, f"{cancer_type}_kfold_detailed_end2end_no_contrastive_{timestamp}.json")
        with open(detailed_path, 'w') as f:
            json.dump(detailed_results, f, indent=2, default=str)

        # Save CSV summary
        csv_data = []
        for fold in simplified_fold_results:
            fold_data = {
                'cancer_type': cancer_type,
                'fusion_type': self.fusion_type,
                'data_source': self.data_source,
                'fold': fold['fold'],
                'best_epoch': fold['best_epoch'],
                'best_test_auc': fold['best_test_auc'],
                'best_test_auprc': fold['best_test_auprc'],
                'best_test_accuracy': fold['best_test_accuracy'],
                'best_test_precision': fold['best_test_precision'],
                'best_test_recall': fold['best_test_recall'],
                'best_test_f1': fold['best_test_f1'],
                'final_test_auc': fold['final_test_auc'],
                'final_test_auprc': fold['final_test_auprc'],
                'final_test_accuracy': fold['final_test_accuracy'],
                'final_test_precision': fold['final_test_precision'],
                'final_test_recall': fold['final_test_recall'],
                'final_test_f1': fold['final_test_f1'],
                'train_pos_count': fold['train_pos_count'],
                'train_neg_count': fold['train_neg_count'],
                'test_pos_count': fold['test_pos_count'],
                'test_neg_count': fold['test_neg_count'],
                'feature_dim': fold.get('feature_dim', 0)
            }

            # Add p-value test results
            if p_value_results:
                for metric, p_result in p_value_results.items():
                    fold_data[f'{metric}_t_stat'] = p_result['t_statistic']
                    fold_data[f'{metric}_p_value'] = p_result['p_value']
                    fold_data[f'{metric}_significant'] = p_result['is_significant']
                    fold_data[f'{metric}_sig_level'] = p_result['significance_level']
                    fold_data[f'{metric}_sig_detail'] = p_result['significance_detail']

            csv_data.append(fold_data)

        df = pd.DataFrame(csv_data)
        csv_path = os.path.join(save_dir, f"{cancer_type}_kfold_summary_end2end_no_contrastive_{timestamp}.csv")
        df.to_csv(csv_path, index=False)

        # Save p-value results summary separately
        p_value_df_data = []
        for metric, p_result in p_value_results.items():
            p_value_df_data.append({
                'cancer_type': cancer_type,
                'fusion_type': self.fusion_type,
                'data_source': self.data_source,
                'metric': metric,
                'mean': summary[metric]['mean'],
                'std': summary[metric]['std'],
                't_statistic': p_result['t_statistic'],
                'p_value': p_result['p_value'],
                'is_significant': p_result['is_significant'],
                'significance_level': p_result['significance_level'],
                'significance_detail': p_result['significance_detail'],
                'test_type': summary[metric]['test_type'],
                'normality': summary[metric]['normality'],
                'shapiro_p': summary[metric]['shapiro_p'],
                'timestamp': timestamp
            })

        p_value_df = pd.DataFrame(p_value_df_data)
        p_value_csv_path = os.path.join(save_dir, f"{cancer_type}_pvalue_summary_end2end_no_contrastive_{timestamp}.csv")
        p_value_df.to_csv(p_value_csv_path, index=False)

        # Save epoch details for each fold
        for fold in fold_results:
            epoch_records_df = pd.DataFrame(fold['epoch_records'])
            epoch_csv_path = os.path.join(save_dir, f"{cancer_type}_fold{fold['fold']}_epoch_details_end2end_no_contrastive_{timestamp}.csv")
            epoch_records_df.to_csv(epoch_csv_path, index=False)

        print(f"\nResults saved to: {detailed_path}")
        print(f"Summary saved to: {csv_path}")
        print(f"P-value summary saved to: {p_value_csv_path}")
        print(f"Epoch details for each fold saved")

    def compare_across_cancers(self, all_results):
        """Compare performance differences across cancer types"""
        if len(all_results) < 2:
            print("Warning: Need at least 2 cancer types for comparison")
            return

        print("\nCross-cancer type performance comparison (End-to-end, no contrastive loss)")
        print("=" * 70)

        # Extract best test AUC for each cancer
        cancer_names = []
        auc_values = []

        for cancer, result in all_results.items():
            cancer_names.append(cancer)
            # Use mean of best test AUC
            mean_auc = result['summary']['best_test_auc']['mean']
            auc_values.append(mean_auc)

        # Perform Kruskal-Wallis H test (non-parametric ANOVA)
        if len(auc_values) >= 2:
            # Collect fold data for all cancers
            all_cancer_data = {}
            for cancer, result in all_results.items():
                fold_aucs = [fold['best_test_auc'] for fold in result['fold_results']]
                all_cancer_data[cancer] = fold_aucs

            # Perform Kruskal-Wallis H test
            try:
                h_stat, p_value_kw = stats.kruskal(*all_cancer_data.values())
                print(f"Kruskal-Wallis H test results:")
                print(f"   H statistic: {h_stat:.4f}")
                print(f"   p-value: {p_value_kw:.6f}")
                print(f"   Significance: {'Significant (p<0.05)' if p_value_kw < 0.05 else 'Not significant'}")

                # If significant, perform pairwise comparisons
                if p_value_kw < 0.05 and len(cancer_names) > 2:
                    print(f"\nPairwise comparison results (Mann-Whitney U test):")
                    comparisons = []
                    for i in range(len(cancer_names)):
                        for j in range(i + 1, len(cancer_names)):
                            u_stat, p_value_mw = stats.mannwhitneyu(
                                all_cancer_data[cancer_names[i]],
                                all_cancer_data[cancer_names[j]]
                            )
                            comparisons.append({
                                'cancer1': cancer_names[i],
                                'cancer2': cancer_names[j],
                                'u_statistic': u_stat,
                                'p_value': p_value_mw,
                                'significant': p_value_mw < 0.05
                            })
                            sig = self.get_star_rating(p_value_mw)
                            print(f"   {cancer_names[i]} vs {cancer_names[j]}: U={u_stat:.1f}, p={p_value_mw:.4f}{sig}")

                    # Save comparison results
                    self.save_cancer_comparison(all_results, comparisons)

            except Exception as e:
                print(f"Warning: Statistical test failed: {e}")

        print(f"\nBest test AUC means per cancer:")
        for cancer, auc in zip(cancer_names, auc_values):
            print(f"   {cancer.upper()}: {auc:.4f}")

    def save_cancer_comparison(self, all_results, comparisons):
        """Save cancer comparison results"""
        save_dir = f"./kfold_results_simple_gcn_{self.fusion_type}_end2end_no_contrastive_{self.data_source.lower()}"
        os.makedirs(save_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create comparison data
        comparison_data = []
        for comp in comparisons:
            comparison_data.append({
                'cancer1': comp['cancer1'],
                'cancer2': comp['cancer2'],
                'u_statistic': comp['u_statistic'],
                'p_value': comp['p_value'],
                'significant': comp['significant'],
                'significance_level': self.get_star_rating(comp['p_value']),
                'fusion_type': self.fusion_type,
                'data_source': self.data_source,
                'timestamp': timestamp
            })

        # Save to CSV
        comparison_df = pd.DataFrame(comparison_data)
        comparison_path = os.path.join(save_dir, f"cancer_comparison_end2end_no_contrastive_{timestamp}.csv")
        comparison_df.to_csv(comparison_path, index=False)
        print(f"Cancer comparison results saved to: {comparison_path}")

    def train_all_cancers_kfold(self, data_path, pkl_file):
        """Train all enabled cancer types"""
        enabled_cancers = self.config['ENABLED_CANCERS']

        print(f"Starting {len(enabled_cancers)} cancer types specific cancer 5-fold cross-validation (End-to-end, no contrastive loss):")
        print(f"Fusion type: {self.fusion_type}")
        print(f"Data path: {data_path}")
        print(f"PKL file: {pkl_file}")
        for cancer in enabled_cancers:
            print(f"   - {cancer.upper()}")

        all_results = {}
        for cancer in enabled_cancers:
            try:
                results = self.train_single_cancer_kfold(cancer, data_path, pkl_file)
                all_results[cancer] = results
                print("=" * 70)
            except Exception as e:
                print(f"Error: {cancer.upper()} training failed: {e}")
                import traceback
                traceback.print_exc()

        # If multiple cancer types were trained, compare them
        if len(all_results) >= 2:
            self.compare_across_cancers(all_results)

        return all_results


def main():
    parser = argparse.ArgumentParser(description='MOE specific cancer 5-fold cross-validation training - End-to-end (no contrastive loss)')
    parser.add_argument('--config', type=str, default='MOE-config.yaml', help='Configuration file path')
    parser.add_argument('--cancer', type=str, default='all', help='Specify cancer type or all to train all')
    parser.add_argument('--fusion-type', type=str, default=None, help='Feature fusion type: simple_mlp, mlp, attention')
    parser.add_argument('--epochs', type=int, default=300, help='Number of training epochs')
    parser.add_argument('--data-source', type=str, default='CPDB', choices=['STRING', 'CPDB'], 
                       help='Data source: STRING or CPDB')
    parser.add_argument('--data-path', type=str, default='data/CPDB/', 
                       help='Path to data directory')
    parser.add_argument('--pkl-file', type=str, default='CPDB_data.pkl',
                       help='PKL file name (e.g., STRING_data.pkl or CPDB_data.pkl)')

    args = parser.parse_args()

    # Set data path and pkl file based on data source if not explicitly provided
    if args.data_source == 'STRING':
        if args.data_path == 'data/CPDB/':
            args.data_path = 'data/STRING/'
        if args.pkl_file == 'CPDB_data.pkl':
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
    print(f"  Fusion type: {args.fusion_type if args.fusion_type else 'from config'}")

    try:
        trainer = MOEKFoldTrainerSimpleGCN(args.config, total_epochs=args.epochs, data_source=args.data_source)

        # If fusion type specified in command line, override config
        if args.fusion_type:
            if 'FEATURE_FUSION' not in trainer.config:
                trainer.config['FEATURE_FUSION'] = {}
            trainer.config['FEATURE_FUSION']['fusion_type'] = args.fusion_type
            trainer.fusion_type = args.fusion_type
            print(f"Using command line specified fusion type: {args.fusion_type}")

        if args.cancer.lower() == 'all':
            results = trainer.train_all_cancers_kfold(args.data_path, args.pkl_file)
        else:
            if args.cancer.lower() in trainer.config['CANCER_INDICES']:
                results = trainer.train_single_cancer_kfold(args.cancer.lower(), args.data_path, args.pkl_file)
            else:
                print(f"Error: Unsupported cancer type: {args.cancer}")
                print(f"Supported cancer types: {list(trainer.config['CANCER_INDICES'].keys())}")

    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()