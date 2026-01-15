# -*- coding: utf-8 -*-
import torch
from deeprobust.graph.data import Dataset
from dataset import MyDataset
from gnn_noise.arguments import parse_args
from model.gcn4original_graph import GCN_Model
from visualization import visualize_node_embeddings
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.utils import from_scipy_sparse_matrix
from tqdm import tqdm

if __name__ == '__main__':
    args = parse_args()
    data = MyDataset(root=args.root, name=args.dataset_name, val_size=args.val_size,
                     test_size=args.test_size, noise_ratio=args.noise_ratio)
    features, adj, labels = data.features, data.adj, data.labels
    idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test

    model = GCN_Model(
        nfeat=data.features.shape[1],
        nhid=args.hidden,
        nclass=data.labels.max() + 1,
        dropout=args.dropout,
        device=args.device
    )

    best_val_acc, best_test_acc = model.fit(
                                        features=features,
                                        edge_index=adj,
                                        labels=labels,
                                        idx_train=idx_train,
                                        idx_val=idx_val,
                                        idx_test=idx_test,
                                        lr=args.lr,
                                        weight_decay=args.weight_decay,
                                        epochs=args.epochs,
                                        verbose=True
                                    )

    file_path = args.dataset_name + '_' + args.noise_type + "_" + str(args.noise_ratio) + '.txt'
    with open(file_path, 'a', encoding='utf-8') as f:
        f.write(f'{best_test_acc}\n')


    # features, edge_index, edge_weight, labels, idx_train, idx_val, idx_test = (
    #     model.adjust_data(features, adj, labels, idx_train))
    # _, z = model(features, edge_index, edge_weight)
    # visualize_node_embeddings(z, adj, labels, title="My GNN Embedding", draw_edges=True)
