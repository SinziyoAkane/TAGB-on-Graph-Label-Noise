# -*- coding: utf-8 -*-
import torch
from deeprobust.graph.data import Dataset
from dataset import *
from gnn_noise.arguments import parse_args
from model.GCNEncoder import GCNEncoder
from visualization import visualize_node_embeddings
from utils import *
from model.gcn4update_datasets import gcn4classier
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.utils import from_scipy_sparse_matrix
from tqdm import tqdm
import HyperBallCluster

if __name__ == '__main__':
    args = parse_args()
    true_data = MyDataset(root=args.root, name=args.dataset_name, val_size=args.val_size,
                          test_size=args.test_size, noise_ratio=0.0)
    true_label = true_data.labels
    true_label = torch.LongTensor(true_label).to("cuda:0")

    data = MyDataset(root=args.root, name=args.dataset_name, val_size=args.val_size,
                     test_size=args.test_size, noise_ratio=args.noise_ratio)
    labels = data.labels
    idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test

    features, edge_index, edge_weight = load_graph_npz("./data/cora/update_cora.npz", device='cuda:0')

    labels = torch.LongTensor(labels).to("cuda:0")

    model = gcn4classier(
        nfeat=features.shape[1],
        nhid=args.hidden,
        nclass=labels.max() + 1,
        dropout=args.dropout,
        device=args.device
    )

    model.fit(
        features=features,
        edge_index=edge_index,
        edge_weight=edge_weight,
        labels=labels,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        verbose=True
    )

    data = np.load("./data/cora/balls_cora.npz", allow_pickle=True)  # 如果有 object 类型必须加 allow_pickle=True
    results = data["results"]
    #
    predict_label = model.forward(features, edge_index, edge_weight)

    features = features.detach().cpu().numpy()
    predict_label = predict_label.detach().cpu().numpy()
    true_label = true_label.detach().cpu().numpy()

    GB_predict = match_nodes_to_predictions(results, features=features, predict_label=predict_label)
    result = add_labels_to_nested_list(GB_predict, labels)

    ablation_analyze_consistency(GB_predict, GB_true)

