# -*- coding: utf-8 -*-
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import from_scipy_sparse_matrix
import numpy as np
import scipy.sparse as sp
from gnn_noise.loss import contrastive_loss
from gnn_noise.model.GCNEncoder import GCNEncoder as G
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from deeprobust.graph.defense import GCN
import logging
from gnn_noise.utils import *
from torch.optim import Adam
from gnn_noise.arguments import parse_args

args = parse_args()


class Trainer:

    def __init__(self, update_model, detect_model, features, edge_index,
                 edge_weight, labels, idx_train, idx_val=None, idx_test=None, device='cpu'):
        super(Trainer, self).__init__()
        self.device = device
        self.update_model = update_model
        self.detect_model = detect_model
        self.features, self.edge_index, self.edge_weight = features, edge_index, edge_weight
        self.labels, self.idx_train, self.idx_val, self.idx_test = labels, idx_train, idx_val, idx_test

        self.update_optimizer = Adam(self.update_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.detect_optimizer = Adam(self.detect_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def fit(self):

        warm_best_val_acc = 0
        warm_best_test_acc = 0
        # in warm up, the global best test accuracy
        global_best_test_acc = 0
        warm_best_epoch = 0
        warm_best_state_dict = None

        # 预热噪声检测模型和标签更新模型
        logging.info("=================Warm up model==========================")
        print("===========================预热模型================================")
        for epoch in range(1, args.warm_epochs + 1):

            self.update_model.train()
            self.update_optimizer.zero_grad()
            update_out = self.update_model.forward(self.features, self.edge_index, self.edge_weight)
            update_loss = F.cross_entropy(update_out[self.idx_train], self.labels[self.idx_train])
            update_acc_train = self.accuracy(update_out[self.idx_train], self.labels[self.idx_train])
            update_loss.backward()
            self.update_optimizer.step()

            self.detect_model.train()
            self.detect_optimizer.zero_grad()
            detect_out = self.detect_model.forward(self.features, self.edge_index, self.edge_weight)
            detect_loss = F.cross_entropy(detect_out[self.idx_train], self.labels[self.idx_train])
            detect_acc_train = self.accuracy(detect_out[self.idx_train], self.labels[self.idx_train])
            detect_loss.backward()
            self.detect_optimizer.step()

            # ====== 验证集评估 ======
            self.update_model.eval()
            self.detect_model.eval()
            with torch.no_grad():
                update_out = self.update_model.forward(self.features, self.edge_index, self.edge_weight)
                detect_out = self.detect_model.forward(self.features, self.edge_index, self.edge_weight)

                if self.idx_val is not None:
                    update_acc_val = self.accuracy(update_out[self.idx_val], self.labels[self.idx_val])
                    detect_acc_val = self.accuracy(detect_out[self.idx_val], self.labels[self.idx_val])
                else:
                    update_acc_train, detect_acc_train = torch.tensor(0.0), 0.0

                if self.idx_test is not None:
                    update_acc_test = self.accuracy(update_out[self.idx_test], self.labels[self.idx_test])
                    detect_acc_test = self.accuracy(detect_out[self.idx_test], self.labels[self.idx_test])
                else:
                    update_acc_test, detect_acc_test = 0.0, 0.0

            # ====== when val accuracy is best, save corresponding test accuracy======
            if self.idx_val is not None and update_acc_val > warm_best_val_acc:
                warm_best_val_acc = update_acc_val
                warm_best_test_acc = update_acc_test
                warm_best_epoch = epoch
                warm_best_state_dict = {
                    "update_model": {k: v.clone() for k, v in self.update_model.state_dict().items()},
                    "detect_model": {k: v.clone() for k, v in self.detect_model.state_dict().items()},
                    # "update_optimizer": self.update_optimizer.state_dict(),
                    # "detect_optimizer": self.detect_optimizer.state_dict(),
                }

            if self.idx_test is not None and update_acc_test > global_best_test_acc:
                global_best_test_acc = update_acc_test

            if epoch % 10 == 0:
                print(
                    f"Update model information | Epoch {epoch:03d} | "
                    f"Train Loss: {update_loss:.4f} | Train Acc: {update_acc_train:.4f} | "
                    f"Val Acc: {update_acc_val:.4f} | "
                    f"Test Acc: {update_acc_test:.4f}"
                )
                logging.info(f"Model warm up train information | Epoch {epoch:03d} | "
                             f"Train Loss: {update_loss:.4f} | Train Acc: {update_acc_train:.4f} | "
                             f"Val Acc: {update_acc_val:.4f} | "
                             f"Test Acc: {update_acc_test:.4f}")
                print(
                    f"Detect model information | Epoch {epoch:03d} | "
                    f"Train Loss: {detect_loss:.4f} | Train Acc: {detect_acc_train:.4f} | "
                    f"Val Acc: {detect_acc_val:.4f} | "
                    f"Test Acc: {detect_acc_test:.4f}"
                )
        print(
            f"In warm up stage: Best Val Acc: {warm_best_val_acc:.4f} | Corresponding Test Acc: {warm_best_test_acc:.4f} | "
            f"Global Acc: {global_best_test_acc:.4f}")
        logging.info(f"Best Val Acc: {warm_best_val_acc:.4f} | Corresponding Test Acc: {warm_best_test_acc:.4f} | "
                     f"Global Acc: {global_best_test_acc:.4f}")

        # ====== 恢复到最优模型 ======
        if warm_best_state_dict is not None:
            self.update_model.load_state_dict(warm_best_state_dict["update_model"])
            self.detect_model.load_state_dict(warm_best_state_dict["detect_model"])
            # self.update_optimizer.load_state_dict(warm_best_state_dict["update_optimizer"])
            # self.detect_optimizer.load_state_dict(warm_best_state_dict["detect_optimizer"])
            print(
                f"Warm-up ended at epoch {warm_best_epoch}, restored best model (Val Acc = {warm_best_val_acc:.4f})")

        logging.info("=================Warm up model end==========================")
        print("===========================预热模型结束================================")

        # 预热后的第一次更新数据集
        # code:执行标签更新模型 得到 高置信度的节点的标签idx和其软标签/硬标签 返回 update:【（idx, label）, (idx, label), ..., (idx, label)】
        # 加载聚类好的粒球数据
        balls_file = ('./data/' + args.dataset_name + '/balls_' + args.dataset_name
                      + '_hidden=' + str(args.hidden) + '_n=' + str(args.num_pos) + str(args.num_neg)
                      + '_minsynonyms=' + str(args.min_synonyms) + '.npz')
        ball_data = np.load(balls_file, allow_pickle=True)  # 如果有 object 类型必须加 allow_pickle=True
        results = ball_data["results"]

        print(f"From {balls_file} load balls data")
        logging.info(f"from {balls_file} load balls data")

        # update_predict_label = self.update_model.forward(self.features, self.edge_index, self.edge_weight)
        # update_features = self.features.detach().cpu().numpy()
        # update_predict_label = update_predict_label.detach().cpu().numpy()
        #
        # GB_predict = match_nodes_to_predictions(results, features=update_features, predict_label=update_predict_label)
        # update_nodes = analyze_consistency(GB_predict)
        #
        # # code:执行噪声检测模型 得到 噪声节点idx 返回detect:【idx1, idx2, ..., idxn】 先试一下直接去标签 也可以用预测的伪标签
        # detect_predict_label = self.update_model.forward(self.features, self.edge_index, self.edge_weight)
        # res = get_multi_hop_neighbors_batch(self.features, self.edge_index, self.idx_train, hops=2, sim=True, sim_threshold=0.6)
        # noise_nodes, _ = detect_noise_nodes(detect_predict_label, self.labels, res, n=5, m=0.8)
        # # code:更新数据集 idx_train-噪声节点idx, 然后 idx_train+高置信度idx，但加上的idx从返回的update里面取标签
        # clean_train_idx, pseudo_idx, label = update_training_set(self.idx_train, self.labels, update_nodes, noise_nodes)
        # code:训练n个epoch，然后重复执行更新和识别策略
        logging.info("============================Train model=============================")
        print("===========================训练模型================================")

        # Formal train accuracy
        best_test_acc = 0
        best_state_dict = None
        clean_train_idx = self.idx_train
        clean_label = self.labels
        for epoch in range(1, args.epochs + 1):
            # Every five epochs we execute update train datasets and detect noise nodes
            if epoch == 1 or epoch % 5 == 0:
                logging.info(f"*************"
                             f"Record iterative changes in update train datasets and detect nodes*************")
                update_predict_label = self.update_model.forward(self.features, self.edge_index, self.edge_weight)

                # GB_predict = match_nodes_to_predictions(results, features=self.features,
                #                                         predict_label=update_predict_label)
                GB_predict = match_nodes_to_predictions_fast(results, features=self.features,
                                                             predict_label=update_predict_label)
                # return [(idx, label), (idx, label), ...]
                # threshold = 0.80 if epoch <= 30 else 0.90
                threshold = 0.80
                update_nodes = analyze_consistency(GB_predict, threshold=threshold)
                logging.info(f"Add {len(update_nodes)} nodes into train datasets.(include original train nodes)")

                # =====================================
                # code:执行噪声检测模型 得到 噪声节点idx 返回detect:【idx1, idx2, ..., idxn】 先试一下直接去标签 也可以用预测的伪标签
                # detect_predict_label = self.update_model.forward(self.features, self.edge_index, self.edge_weight)
                # # 识别噪声节点 是只实现原本得idx-train里面得节点还是说在每次更新标签节点后再识别一下
                # # return [(idx, neighbor1, neighbor2,...), (idx, neighbor1, neighbor2,...), ...]
                # res = get_multi_hop_neighbors_batch(self.features, self.edge_index, self.idx_train, hops=2, sim=True,
                #                                     sim_threshold=0.6)
                # # return [idx1, idx2, ...] [label1, label2, ...]
                # noise_nodes, _ = detect_noise_nodes(detect_predict_label, self.labels, res, n=5, m=0.8)
                # logging.info(f"Detect {len(noise_nodes)} nodes in train datasets")
                noise_nodes = []
                #  ==============================================

                # code:更新数据集 idx_train-噪声节点idx, 然后 idx_train+高置信度idx，但加上的idx从返回的update里面取标签
                # 最开始的版本 没有下面这句，是每次都从固定的idx_train里面添加节点，下面这句的意思就是 每次迭代的增加，在上一次增加的idx里面继续增加,
                # 可能效果会好？  不一定，因为每次添加都会有误差，可能会造成误差累积
                # return clean_train_idx, pseudo_idx [idx1,idx2, ...], [idx'1, idx'2, ...], clean_label更新后得label
                clean_train_idx, pseudo_idx, clean_label \
                    = update_training_set(clean_train_idx, self.labels, update_nodes, noise_nodes)
                # 最开始的
                # clean_train_idx, pseudo_idx, label = update_training_set(self.idx_train, self.labels, update_nodes,
                #                                                          noise_nodes)
                logging.info(f"*************Record end*************")

            self.update_model.train()
            self.update_optimizer.zero_grad()
            update_out = self.update_model.forward(self.features, self.edge_index, self.edge_weight)
            update_loss = F.cross_entropy(update_out[clean_train_idx], clean_label[clean_train_idx])
            update_acc_train = self.accuracy(update_out[clean_train_idx], self.labels[clean_train_idx])
            update_loss.backward()
            self.update_optimizer.step()

            self.detect_model.train()
            self.detect_optimizer.zero_grad()
            detect_out = self.detect_model.forward(self.features, self.edge_index, self.edge_weight)
            detect_loss = F.cross_entropy(detect_out[clean_train_idx], clean_label[clean_train_idx])
            detect_acc_train = self.accuracy(detect_out[clean_train_idx], self.labels[clean_train_idx])
            detect_loss.backward()
            self.detect_optimizer.step()

            # ====== 验证集评估 ======
            self.update_model.eval()
            self.detect_model.eval()
            with torch.no_grad():
                update_out = self.update_model.forward(self.features, self.edge_index, self.edge_weight)
                detect_out = self.detect_model.forward(self.features, self.edge_index, self.edge_weight)

                if self.idx_val is not None:
                    update_acc_val = self.accuracy(update_out[self.idx_val], self.labels[self.idx_val])
                    detect_acc_val = self.accuracy(detect_out[self.idx_val], self.labels[self.idx_val])
                else:
                    update_acc_train, detect_acc_train = torch.tensor(0.0), 0.0

                if self.idx_test is not None:
                    update_acc_test = self.accuracy(update_out[self.idx_test], self.labels[self.idx_test])
                    detect_acc_test = self.accuracy(detect_out[self.idx_test], self.labels[self.idx_test])
                else:
                    update_acc_test, detect_acc_test = 0.0, 0.0

            if self.idx_test is not None and update_acc_test > best_test_acc:
                best_test_acc = update_acc_test
                best_state_dict = {k: v.clone() for k, v in self.update_model.state_dict().items()}

            if epoch % 2 == 0:
                print(
                    f"Update model information | Epoch {epoch:03d} | "
                    f"Train Loss: {update_loss:.4f} | Train Acc: {update_acc_train:.4f} | "
                    f"Val Acc: {update_acc_val:.4f} | "
                    f"Test Acc: {update_acc_test:.4f}"
                )
                logging.info(
                    f"Formal model training information | Epoch {epoch:03d} | "
                    f"Train Loss: {update_loss:.4f} | Train Acc: {update_acc_train:.4f} | "
                    f"Val Acc: {update_acc_val:.4f} | "
                    f"Test Acc: {update_acc_test:.4f}"
                )
                print(
                    f"Detect model information | Epoch {epoch:03d} | "
                    f"Train Loss: {detect_loss:.4f} | Train Acc: {detect_acc_train:.4f} | "
                    f"Val Acc: {detect_acc_val:.4f} | "
                    f"Test Acc: {detect_acc_test:.4f}"
                )
        print(f"In formal train stage: Best Test Acc: {best_test_acc:.4f}")
        logging.info(f"In formal train stage: Best Test Acc: {best_test_acc:.4f}")

        if best_state_dict is not None:
            self.get_unique_weightfile(best_state_dict)

        logging.info("============================train model end=============================")
        print("===========================训练模型结束================================")

        # return best_test_acc

    def get_unique_weightfile(self, best_state_dict):
        # 权重保存目录
        weight_dir = f'./weight/train/{args.dataset_name}'
        os.makedirs(weight_dir, exist_ok=True)

        # 不变的权重文件名部分
        base_name = (f'noise_type={args.noise_type}_noise_ratio={args.noise_ratio}_hidden={args.hidden}_n={args.num_pos}{args.num_neg}'
                     f'_minsynonyms={args.min_synonyms}_t={args.t_low}_{args.t_high}.pth')

        # 从 1 开始查找可用编号
        i = 1
        while True:
            weight_file = os.path.join(weight_dir, f'{i}-{base_name}')
            if not os.path.exists(weight_file):
                break
            i += 1

        # 保存模型权重
        torch.save(best_state_dict, weight_file)
        print(f"Model weight has been saved in: {weight_file}")
        logging.info(f"Model weight has been saved in: {weight_file}")
        # return weight_file

    @staticmethod
    def accuracy(output, labels):
        preds = output.max(1)[1].type_as(labels)
        correct = preds.eq(labels).double()
        return correct.sum() / len(labels)