# -*- coding: utf-8 -*-
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import from_scipy_sparse_matrix
import numpy as np
import scipy.sparse as sp

from gnn_noise.arguments import parse_args
from gnn_noise.loss import contrastive_loss
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from gnn_noise.utils import adjust_data
from deeprobust.graph.defense import GCN


args = parse_args()
# 你也可以自定义GCN，但这里直接用deeprobust内置GCN
class GCNEncoder(nn.Module):
    """
        与 deeprobust.graph.defense.GCN 对齐的 PyG 版实现。
        结构：
            GCNConv -> ReLU -> Dropout -> GCNConv
        """

    def __init__(self, nfeat, nhid, dropout=0.5, with_relu=True, device='cpu'):
        super(GCNEncoder, self).__init__()
        self.gc1 = GCNConv(nfeat, nhid, add_self_loops=True)
        self.gc2 = GCNConv(nhid, nhid, add_self_loops=True)
        self.dropout = dropout
        self.with_relu = with_relu
        self.device = device
        self.to(device)

    def forward(self, x, edge_index, edge_weight=None):
        x = self.gc1(x, edge_index, edge_weight)
        if self.with_relu:
            x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gc2(x, edge_index, edge_weight)
        return x

    def fit(self, features, adj, lr=0.01, weight_decay=5e-4, epochs=50, verbose=True):
        """
        与 deeprobust.GCN.fit 对齐的训练接口
        """
        features, edge_index, edge_weight = adjust_data(features=features, edge_index=adj, device=self.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)

        for epoch in range(1, epochs + 1):
            self.train()
            optimizer.zero_grad()
            output = self.forward(features, edge_index, edge_weight)

            # 基于邻接矩阵采样正负样本对
            pos_pairs, neg_pairs = self.sample_neighbors(adj, num_pos=args.num_pos, num_neg=args.num_neg)
            # 损失
            loss_train = contrastive_loss(output, pos_pairs, neg_pairs, margin=0.4)
            loss_train.backward()
            optimizer.step()

            print(f"Epoch {epoch:03d} | Train Loss: {loss_train.item():.4f}")
            logging.info(f"Epoch {epoch:03d} | Train Loss: {loss_train.item():.4f}")

        weight_path = ('./weight/encode/' + str(args.dataset_name) + '-contrast-hidden='
                       + str(args.hidden) + "-n=" + str(args.num_pos) + str(args.num_neg) + '.pth')
        torch.save(self.state_dict(), weight_path)

    # 选择正负样本对
    def sample_neighbors(self, adj, num_pos=5, num_neg=5):
        n = adj.shape[0]
        pos_pairs = []
        neg_pairs = []

        for i in range(n):
            neighbors = adj.getrow(i).indices  # 相邻节点
            non_neighbors = np.setdiff1d(np.arange(n), np.append(neighbors, i))

            # 随机选 x 个邻居作为正样本
            if len(neighbors) > 0:
                pos = np.random.choice(neighbors, min(num_pos, len(neighbors)), replace=False)
                pos_pairs.extend([(i, j) for j in pos])

            # 随机选 y 个非邻居作为负样本
            neg = np.random.choice(non_neighbors, num_neg, replace=False)
            neg_pairs.extend([(i, j) for j in neg])

        return pos_pairs, neg_pairs

    @staticmethod
    def accuracy(output, labels):
        preds = output.max(1)[1].type_as(labels)
        correct = preds.eq(labels).double()
        correct = correct.sum()
        return correct / len(labels)
