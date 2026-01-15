# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import from_scipy_sparse_matrix
import numpy as np
import scipy.sparse as sp
from gnn_noise.loss import *
from gnn_noise.model.GCNEncoder import GCNEncoder as G
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from deeprobust.graph.defense import GCN
from gnn_noise.arguments import parse_args

args = parse_args()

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

    def adjust_data(self, features, edge_index):
        # adj 转换为 PyG 所需的 edge_index, edge_weight
        edge_index, edge_weight = from_scipy_sparse_matrix(edge_index)
        edge_index, edge_weight = edge_index.to(self.device), edge_weight.to(torch.float32).to(self.device)

        # feature 转换为 dense tensor
        if sp.issparse(features):
            features = torch.FloatTensor(features.toarray())
        else:
            features = torch.FloatTensor(np.array(features))
        features = features.to(self.device)
        return features, edge_index, edge_weight

    def fit(self, features, adj, train_idx, lr=0.01, weight_decay=5e-4, epochs=50, verbose=True):
        """
        与 deeprobust.GCN.fit 对齐的训练接口
        """

        features, edge_index, edge_weight = self.adjust_data(features, adj)
        pos_pairs, neg_pairs = self.sample_node_pairs(adj, train_idx)

        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)

        for epoch in range(epochs):
            self.train()
            optimizer.zero_grad()
            output = self.forward(features, edge_index, edge_weight)

            # 损失
            # loss_train = neighbor_pull_push_loss(output, edge_index, train_idx)
            loss_train = neighbor_pull_loss_cosine(output, pos_pairs, neg_pairs)
            loss_train.backward()
            optimizer.step()

            if verbose and epoch % 10 == 0:
                print(f"Epoch {epoch:03d} | Train Loss: {loss_train.item():.4f}")
        torch.save(self.state_dict(), f"./weight/detect_nodes1.pth")

    def sample_node_pairs(self, adj, node_list, num_pos=None, num_neg=5):
        """
        对指定节点集合，返回它们的邻居（正样本）和非邻居（负样本）

        参数:
            adj: scipy.sparse 矩阵，邻接矩阵
            node_list: list[int]，指定的节点编号集合
            num_pos: int or None，取的邻居数量（None 表示取全部邻居）
            num_neg: int，取的非邻居数量
        返回:
            pos_pairs: [(i, j)]，邻居对
            neg_pairs: [(i, j)]，非邻居对
        """
        n = adj.shape[0]
        pos_pairs, neg_pairs = [], []

        for i in node_list:
            neighbors = adj.getrow(i).indices
            non_neighbors = np.setdiff1d(np.arange(n), np.append(neighbors, i))

            # 取全部或部分邻居
            if len(neighbors) > 0:
                if num_pos is None or num_pos >= len(neighbors):
                    pos = neighbors
                else:
                    pos = np.random.choice(neighbors, num_pos, replace=False)
                pos_pairs.extend([(i, j) for j in pos])

            # 随机取 num_neg 个非邻居
            if len(non_neighbors) > 0:
                num_neg_eff = min(num_neg, len(non_neighbors))
                neg = np.random.choice(non_neighbors, num_neg_eff, replace=False)
                neg_pairs.extend([(i, j) for j in neg])

        return pos_pairs, neg_pairs


class Classify(nn.Module):
    """
    两层 MLP 分类头：
        输入 -> Linear -> ReLU -> Dropout -> Linear -> 输出
    """
    def __init__(self, nhid, nclass, hidden=16, dropout=0.5, device='cpu'):
        super(Classify, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(nhid, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, nclass)
        )
        self.device = device
        self.to(device)

    def forward(self, x):
        return F.log_softmax(self.mlp(x), dim=1)


class GCN_Model(nn.Module):
    """
    整体 GCN 模型:
        编码器 (GCNEncoder) + 分类头 (Classify)
    """

    def __init__(self, nfeat, nhid, nclass, dropout=0.5, pretrained=False, device='cpu'):
        super(GCN_Model, self).__init__()
        if pretrained:
            self.encoder = G(nfeat, nhid, dropout, with_relu=True, device=device)
            state_dict = torch.load(f"./weight/encode/contrast-hidden{str(args.hidden)}.pth", map_location=device)
            self.encoder.load_state_dict(state_dict)
        else:
            self.encoder = GCNEncoder(nfeat, nhid, dropout, with_relu=True, device=device)

        self.classifier = Classify(nhid=nhid, nclass=nclass, dropout=dropout, device=device)
        self.device = device
        self.to(device)

    def forward(self, x, edge_index, edge_weight=None):
        z = self.encoder(x, edge_index, edge_weight)
        out = self.classifier(z)
        return out, z

    def adjust_data(self, features, edge_index, labels, idx_train, idx_val=None, idx_test=None):
        # adj 转换为 PyG 所需的 edge_index, edge_weight
        edge_index, edge_weight = from_scipy_sparse_matrix(edge_index)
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
        if idx_test is not None:
            idx_test = torch.LongTensor(idx_test).to(self.device)
        return features, edge_index, edge_weight, labels, idx_train, idx_val, idx_test

    def fit(
            self,
            features,
            edge_index,
            labels,
            idx_train,
            idx_val=None,
            idx_test=None,
            lr=0.01,
            weight_decay=5e-4,
            epochs=200,
            verbose=True,
    ):
        """
        模型训练接口：
            features: 节点特征张量 [N, F]
            edge_index: 图的边索引 [2, E]
            labels: 节点标签张量 [N]
            idx_train, idx_val, idx_test: 训练 / 验证 / 测试节点索引
        """
        features, edge_index, edge_weight, labels, idx_train, idx_val, idx_test = self.adjust_data(
            features=features,
            edge_index=edge_index,
            labels=labels,
            idx_train=idx_train,
            idx_val=idx_val,
            idx_test=idx_test
        )

        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        best_val_acc = 0
        best_test_acc = 0
        best_state_dict = None

        for epoch in range(1, epochs+1):
            self.train()
            optimizer.zero_grad()

            out, _ = self.forward(features, edge_index, edge_weight)
            loss_train = F.nll_loss(out[idx_train], labels[idx_train])
            acc_train = self.accuracy(out[idx_train], labels[idx_train])

            loss_train.backward()
            optimizer.step()

            # ====== 验证集评估 ======
            self.eval()
            with torch.no_grad():
                out, _ = self.forward(features, edge_index, edge_weight)

                if idx_val is not None:
                    loss_val = F.nll_loss(out[idx_val], labels[idx_val])
                    acc_val = self.accuracy(out[idx_val], labels[idx_val])
                else:
                    loss_val, acc_val = torch.tensor(0.0), 0.0

                if idx_test is not None:
                    acc_test = self.accuracy(out[idx_test], labels[idx_test])
                else:
                    acc_test = 0.0

            # ====== 保存最优模型 ======
            if idx_val is not None and acc_val > best_val_acc:
                best_val_acc = acc_val
                best_test_acc = acc_test
                best_state_dict = {k: v.clone() for k, v in self.state_dict().items()}

            if verbose and epoch % 10 == 0:
                print(
                    f"Epoch {epoch:03d} | "
                    f"Train Loss: {loss_train:.4f} | Train Acc: {acc_train:.4f} | "
                    f"Val Loss: {loss_val:.4f} | Val Acc: {acc_val:.4f} | "
                    f"Test Acc: {acc_test:.4f}"
                )

        # ====== 恢复最佳参数 ======
        if best_state_dict is not None:
            self.load_state_dict(best_state_dict)

        if verbose:
            print(f"Best Val Acc: {best_val_acc:.4f} | Corresponding Test Acc: {best_test_acc:.4f}")

        # torch.save(self.state_dict(), "./weight/detect.pth")
        return best_val_acc, best_test_acc

    @staticmethod
    def accuracy(output, labels):
        preds = output.max(1)[1].type_as(labels)
        correct = preds.eq(labels).double()
        return correct.sum() / len(labels)