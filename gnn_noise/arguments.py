# -*- coding: utf-8 -*-
import argparse
import torch
def parse_args():
    parser = argparse.ArgumentParser(description="GCN Node Classification Configuration")

    # ------------------------------- Dataset & Path -------------------------------
    parser.add_argument('--dataset_name', type=str, default='cora',
                        help='Dataset name (e.g., cora, citeseer, pubmed, coauthor_cs, wikics, dblp)')
    parser.add_argument('--root', type=str, default='./data',
                        help='Root path of the dataset')

    # ------------------------------- Granular ball cluster Hyperparameters -------------------------------
    parser.add_argument('--min_synonyms', type=int, default=50,
                        help='The min nodes in each granular ball')

    # ------------------------------- Training Hyperparameters -------------------------------
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.09,
                        help='Dropout rate')
    parser.add_argument('--hidden', type=int, default=64,
                        help='Hidden layer size')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='Weight decay (L2 regularization)')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')
    parser.add_argument('--warm_epochs', type=int, default=50,
                        help='Number of warm training epochs')

    # ------------------------------- Update Graph Data Hyperparameters -------------------------------
    parser.add_argument('--contrast_epochs', type=int, default=50,
                        help='Encode model epochs')
    parser.add_argument('--num_pos', type=int, default=5,
                        help='Positive pairs of contrastive learning')
    parser.add_argument('--num_neg', type=int, default=5,
                        help='Negative pairs of contrastive learning')
    parser.add_argument('--t_low', type=float, default=0.003,
                        help='Delete edge that below t_low')
    parser.add_argument('--t_high', type=float, default=0.01,
                        help='Add edge that above t_high')

    # ------------------------------- Sample selection Hyperparameters -------------------------------
    parser.add_argument('--threshold', type=float, default=0.8,
                        help='Add sample consistency threshold')
    parser.add_argument('--hops', type=int, default=2,
                        help='Capture the n-th order neighbors of a node')
    parser.add_argument('--sim', type=bool, default=True,
                        help='Whether to adopt neighbor similarity')
    parser.add_argument('--sim_threshold', type=float, default=0.6,
                        help='Neighbor similarity threshold')
    parser.add_argument('--alpha', type=float, default=0.4,
                        help='Balance of pseudo and original training')

    # ------------------------------- Noise & Split -------------------------------
    parser.add_argument('--noise_ratio', type=float, default=0.6,
                        help='Label noise ratio')
    parser.add_argument('--noise_type', type=str, default="asym",
                        help='Label noise type')
    parser.add_argument('--val_size', type=float, default=0.05,
                        help='Validation set ratio')
    parser.add_argument('--test_size', type=float, default=0.90,
                        help='Test set ratio')

    # ------------------------------- Device -------------------------------
    parser.add_argument('--device', type=str,
                        default='cuda:0' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for training (cuda or cpu)')

    args = parser.parse_args()
    return args