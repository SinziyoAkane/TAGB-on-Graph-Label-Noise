# -*- coding: utf-8 -*-
import torch
from deeprobust.graph.data import Dataset
from dataset import *
from gnn_noise.arguments import parse_args
from gnn_noise.model.gcn4update_datasets import gcn4classier
from model.gcn4detect_nodes import *
from model.GCNEncoder import *
from visualization import *
from utils import *
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.utils import from_scipy_sparse_matrix
from tqdm import tqdm
import HyperBallCluster

if __name__ == '__main__':
    args = parse_args()
    data = MyDataset(root=args.root, name=args.dataset_name, val_size=args.val_size,
                     test_size=args.test_size, noise_ratio=0)
    ture_label = data.labels
    # 自定义加载
    # data = MyDataset(root=args.root, name=args.dataset_name, val_size=args.val_size,
    #                  test_size=args.test_size, noise_ratio=args.noise_ratio)
    #
    # features, adj, labels = data.features, data.adj, data.labels
    # idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test
    #
    # if args.noise_ratio > 0:
    #     idx_noise = data.idx_noise
    #
    # # 加载模型
    # model = GCN_Model(
    #     nfeat=data.features.shape[1],
    #     nhid=args.hidden,
    #     nclass=data.labels.max() + 1,
    #     dropout=args.dropout,
    #     device=args.device
    # )
    #
    # # 训练模型
    # model.fit(
    #     features=features,
    #     edge_index=adj,
    #     labels=labels,
    #     idx_train=idx_train,
    #     idx_val=idx_val,
    #     idx_test=idx_test,
    #     lr=0.01,
    #     weight_decay=5e-4,
    #     epochs=args.epochs,
    #     verbose=True
    # )

    data = MyDataset(root=args.root, name=args.dataset_name, val_size=args.val_size,
                     test_size=args.test_size, noise_ratio=args.noise_ratio)
    features0, adj, labels = data.features, data.adj, data.labels
    idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test

    features, edge_index, edge_weight = load_graph_npz("./data/cora/update_cora.npz", device='cuda:0')

    labels = torch.LongTensor(labels).to("cuda:0")
    if args.noise_ratio > 0:
        idx_noise = data.idx_noise

    # 加载模型
    model = gcn4classier(
        nfeat=features.shape[1],
        nhid=args.hidden,
        nclass=labels.max() + 1,
        dropout=args.dropout,
        device=args.device
    )

    # 训练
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
    out = model.forward(features, edge_index, edge_weight)
    # 加载权重
    # print("=================================加载模型权重=====================================")
    # model.load_state_dict(torch.load(f"./weight/detect.pth", map_location=args.device))
    # # model.test(features, adj, labels, idx_test, title="Cora Embedding", use_pred=False)
    # 节点表示
    features1, edge_index1, edge_weight1 = adjust_data(features=features0, edge_index=adj, device=args.device)
    # model.eval()
    # with torch.no_grad():
    #     out, z = model(features, edge_index, edge_weight)

    #==============================
    # 加载模型
    # model1 = GCNEncoder(
    #     nfeat=data.features.shape[1],
    #     nhid=args.hidden,
    #     dropout=args.dropout,
    #     device=args.device
    # )
    # model1.load_state_dict(
    #     torch.load(f"./weight/encode/contrast-hidden{str(args.hidden)}.pth", map_location=args.device))
    # model1.eval()
    # with torch.no_grad():
    #     x = model1(features1, edge_index1, edge_weight1)

    # 得到idx_train节点的邻居节点集
    res = get_multi_hop_neighbors_batch(features, edge_index, idx_train, hops=2, sim=True, sim_threshold=0.6)
    # res = get_multi_hop_neighbors_batch(x, edge_index1, idx_train, hops=2, sim=True, sim_threshold=0.6)
    noise_nodes, noise_label = detect_noise_nodes(out, labels, res, n=5, m=0.8)
    print("噪声节点:", noise_nodes)
    print("噪声标签:", noise_label)
    print("真实标签:", ture_label[noise_nodes])
    correct_num, recall, precision = noise_detection_stats(noise_nodes, idx_noise)

    print(f"识别正确数量: {correct_num}")
    print(f"召回率 (Recall): {recall:.2f}")
    print(f"精确率 (Precision): {precision:.2f}")

    # print("=================================节点可视化=====================================")
    # # 可视化
    # visualize_node_embeddings_labeled(h, adj, labels, center_idx=idx_train, title="My GNN Embedding", draw_edges=True)
    #
    # print("=================================粒球聚类=====================================")
    # # 粒球聚类
    # results, centers = HyperBallCluster.main(h, 50)
    # center_list, radii_list = HyperBallCluster.compute_ball_radii(results, centers)
    # np.savez(
    #     "./data/cora/balls_cora.npz",
    #     results=np.array(results, dtype=object),  # 存列表要用 dtype=object
    #     center_list=np.array(center_list, dtype=object),
    #     radii_list=np.array(radii_list)
    # )
    # print(f"聚类完毕，共产生{len(centers)}颗子粒球。")
    #
    # # 粒球中心作为节点，计算其他节点到该中心的距离作为边的权重，太远可取消连线。是否需要先将原图加强一下？像论文那样 先融合一些边信息。
    # print("=================================重构图=====================================")
    # new_features, new_edge_index, new_edge_weight = reconstruct_graph(h, edge_index, edge_weight, center_list)
    #
    # print("=================================计算图节点相似度及增删边=====================================")
    # S = compute_ppr_on_weighted_graph(new_features, new_edge_index, new_edge_weight)
    # update_features, update_edge_index, update_edge_weight \
    #     = update_edges_by_similarity(S, new_features, new_edge_index, new_edge_weight, 0.003, 0.01)
    #
    # print("=================================保存图数据=====================================")
    # save_graph_npz("./data/cora/update_cora.npz", update_features, update_edge_index, update_edge_weight)
    #
    # # print("=================================加载图数据=====================================")
    # # a, b, c = load_graph_npz("./data/cora/update_cora.npz", device='cpu')


