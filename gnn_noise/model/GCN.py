# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import from_scipy_sparse_matrix
import numpy as np
import scipy.sparse as sp
from deeprobust.graph.defense import GCN


# 你也可以自定义GCN，但这里直接用deeprobust内置GCN
class GCNModel(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(GCNModel, self).__init__()
        self.model = GCN(nfeat=nfeat,
                         nclass=nclass,
                         nhid=nhid,
                         dropout=dropout,
                         with_relu=True,
                         with_bias=True,
                         device='cuda' if torch.cuda.is_available() else 'cpu')

    def forward(self, features, adj):
        return self.model(features, adj)


class MyGCN(nn.Module):
    """
        与 deeprobust.graph.defense.GCN 对齐的 PyG 版实现。
        结构：
            GCNConv -> ReLU -> Dropout -> GCNConv
        """

    def __init__(self, nfeat, nhid, nclass, dropout=0.5, with_relu=True, device='cpu'):
        super(MyGCN, self).__init__()
        self.gc1 = GCNConv(nfeat, nhid, add_self_loops=True)
        self.gc2 = GCNConv(nhid, nclass, add_self_loops=True)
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

    def fit(self, features, adj, labels, idx_train, idx_val=None,
            lr=0.01, weight_decay=5e-4, epochs=200, verbose=True):
        """
        与 deeprobust.GCN.fit 对齐的训练接口
        """

        # adj 转换为 PyG 所需的 edge_index, edge_weight
        edge_index, edge_weight = from_scipy_sparse_matrix(adj)
        edge_index, edge_weight = edge_index.to(self.device), edge_weight.to(torch.float32).to(self.device)

        # feature 转换为 dense tensor
        if sp.issparse(features):
            features = torch.FloatTensor(features.toarray())
        else:
            features = torch.FloatTensor(np.array(features))
        features = features.to(self.device)
        labels = torch.LongTensor(labels).to(self.device)
        idx_train = torch.LongTensor(idx_train).to(self.device)
        if idx_val is not None:
            idx_val = torch.LongTensor(idx_val).to(self.device)

        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)

        best_state = None
        best_acc_val = 0.0

        for epoch in range(epochs):
            self.train()
            optimizer.zero_grad()
            output = self.forward(features, edge_index, edge_weight)
            loss_train = F.cross_entropy(output[idx_train], labels[idx_train])
            loss_train.backward()
            optimizer.step()

            # 验证集早停逻辑
            if idx_val is not None:
                self.eval()
                with torch.no_grad():
                    output_val = self.forward(features, edge_index, edge_weight)
                    acc_val = self.accuracy(output_val[idx_val], labels[idx_val])
                if acc_val > best_acc_val:
                    best_acc_val = acc_val
                    best_state = {k: v.cpu() for k, v in self.state_dict().items()}

            if verbose and epoch % 10 == 0:
                print(f"Epoch {epoch:03d} | Train Loss: {loss_train.item():.4f}")

        # 恢复最优模型参数
        if best_state:
            self.load_state_dict(best_state)

    def test(self, features, adj, labels, idx_test):
        self.eval()
        edge_index, edge_weight = from_scipy_sparse_matrix(adj)
        edge_index, edge_weight = edge_index.to(self.device), edge_weight.to(torch.float32).to(self.device)

        if sp.issparse(features):
            features = torch.FloatTensor(features.toarray())
        else:
            features = torch.FloatTensor(np.array(features))
        features = features.to(self.device)
        labels = torch.LongTensor(labels).to(self.device)
        idx_test = torch.LongTensor(idx_test).to(self.device)

        output = self.forward(features, edge_index, edge_weight)
        loss_test = F.cross_entropy(output[idx_test], labels[idx_test])
        acc_test = self.accuracy(output[idx_test], labels[idx_test])
        print(f"Test set results: loss = {loss_test.item():.4f}, accuracy = {acc_test:.4f}")
        return acc_test

    @staticmethod
    def accuracy(output, labels):
        preds = output.max(1)[1].type_as(labels)
        correct = preds.eq(labels).double()
        correct = correct.sum()
        return correct / len(labels)
