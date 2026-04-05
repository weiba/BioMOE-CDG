# BioMoe-CDG
This project implements an end-to-end MOE (Mixture of Experts) model with Large Biological Knowledge for pan-cancer classification

## Introduction

**BioMoe-CDG**  extends the Simplified GCN architecture with Mixture of Experts (MoE) and feature fusion for predicting cancer driver genes. The PPI network is first enhanced through personalized PageRank diffusion to capture higher-order topological relationships. Original features are then fused with VAE-compressed features from large biological models through an multi-feature fusion module, integrating both biological knowledge and pre-trained representations.

During training, the fused features are processed through two augmented views generated via edge dropout and feature masking. These views are then encoded by a shared MoE that dynamically routes features to specialized experts, followed by two independent ChebConv layers that learn view-specific embeddings. The model is optimized through a multi-task objective combining final classification loss, view classification losses, and an auxiliary load balancing loss to ensure balanced expert utilization.


## Requirements
- Python 3.8
- Pytorch 2.4.0+cu111
- torch Geometric 2.6.1
- torch scatter 2.1.2
- torch sparse 0.6.18
- torch cluster 1.6.3
- torch spline conv 1.2.2
- pyyaml 6.0.2

## Data
CPDB Datasets:
|     File Name      |      Format      |    Size     |                         Description                          |
| :----------------: | :--------------: | :---------: | :----------------------------------------------------------: |
|  `CPDB_data.pkl`   |        --        |     --      | This file contains the PPI network, gene features, gene names, and gene label information of the CPDB dataset. |
|     `ppi.pkl`      | torch.sparse_coo | 13627,13627 |       Adjacency matrix (sparse matrix) of PPI network.       |
| `ppi_selfloop.pkl` | torch.sparse_coo | 13627,13627 | Adjacency matrix (sparse matrix) of PPI network with self connection. |
|    `k_sets.pkl`    |       dict       |     --      | It preserves the data partitioning of the model during ten-fold cross-validation tests. |
| `Str_feature.pkl`  |      tensor      |  13627,16   | This is a structural feature obtained through the Node2VEC algorithm on PPI network. |

STRING Datasets:
|     File Name      |      Format      |    Size     |                         Description                          |
| :----------------: | :--------------: | :---------: | :----------------------------------------------------------: |
| `STRING_data.pkl`  |        --        |     --      | This file contains the PPI network, gene features, gene names, and gene label information of the STRING dataset. |
|     `ppi.pkl`      | torch.sparse_coo | 13179,13179 |       Adjacency matrix (sparse matrix) of PPI network.       |
| `ppi_selfloop.pkl` | torch.sparse_coo | 13179,13179 | Adjacency matrix (sparse matrix) of PPI network with self connection. |
|    `k_sets.pkl`    |       dict       |     --      | It preserves the data partitioning of the model during ten-fold cross-validation tests. |
| `Str_feature.pkl`  |      tensor      |  13179,16   | This is a structural feature obtained through the Node2VEC algorithm on PPI network. |

## Running DGCL
Firstly, you should set the hyperparameters of the model through the configuration file
- `drop_edge_rate_1`:edge abandonment probability of Protein-protein network.

- `drop_edge_rate_2`:edge abandonment probability of  graph diffusion network.

- `drop_feature_rate_1`:feature masking probability of Protein-protein network.

- `drop_feature_rate_2`:feature masking probability of  graph diffusion network.

- `drop_feature_rate_2`:feature masking probability of  graph diffusion network.

- `aux_loss_weight`: Load balancing loss weight for MoE experts. [0.001, 0.1].

- `num_experts:` Number of experts.

- `top_k`: Number of experts to activate. 

Then, you can run `python BioMoe-CDG_pancancer.py` to train Pancaner in CPDB dataset or STRING dataset.

If you want to train a single cancer model, you can change the `cancer_type` for training, run `python BioMoe-CDG_15cancer.py ` and choose the cancer type in MOE-config.yaml. 

python BioMoe-CDG_15cancer.py --cancer brca --data-source CPDB --epochs 300
