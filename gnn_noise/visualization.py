# -*- coding: utf-8 -*-
import torch
from torch_geometric.utils import from_scipy_sparse_matrix
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


def visualize_node_embeddings(h, adj, labels, title="Node Embedding Visualization",
                              draw_edges=True, use_pred=False, save_path=None):
    """
    可视化节点表示分布（支持绘制边）

    参数：
        h: 节点表示矩阵 (torch.Tensor 或 numpy.ndarray)，形状 [N, d]
        adj: 邻接矩阵 (scipy sparse)
        labels: 节点标签 (numpy.ndarray 或 torch.Tensor)
        title: 图标题
        draw_edges: 是否绘制节点之间的边
        use_pred: 是否用预测标签上色（如果 h 已是 logits）
    """
    # === 数据准备 ===
    if isinstance(h, torch.Tensor):
        h = h.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()

    # 如果用预测标签
    if use_pred and h.shape[1] > 1:
        color_labels = np.argmax(h, axis=1)
        color_title = "Predicted Labels"
    else:
        color_labels = labels
        color_title = "True Labels"

    # === t-SNE降维 ===
    z_2d = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(h)

    # === 绘图 ===
    plt.figure(figsize=(12, 10))

    if draw_edges:
        edge_index, _ = from_scipy_sparse_matrix(adj)
        edge_index = edge_index.numpy()
        for (src, dst) in edge_index.T:
            plt.plot([z_2d[src, 0], z_2d[dst, 0]],
                     [z_2d[src, 1], z_2d[dst, 1]],
                     color='lightgray', alpha=0.3, linewidth=0.5, zorder=0)

    # 画节点
    plt.scatter(z_2d[:, 0], z_2d[:, 1],
                c=color_labels, cmap="tab10", s=25, alpha=0.9,
                zorder=1, edgecolors='k', linewidths=0.2)

    plt.title(f"{title} ({color_title})", fontsize=16)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    # 保存图片
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()
    plt.show()


def visualize_node_embeddings_labeled(h, adj, labels, center_idx=None, title="Node Embedding Visualization",
                              draw_edges=True, use_pred=False):
    """
    可视化节点表示分布（支持绘制边和中心节点高亮）

    参数：
        h: 节点表示矩阵 (torch.Tensor 或 numpy.ndarray)，形状 [N, d]
        adj: 邻接矩阵 (scipy sparse)
        labels: 节点标签 (numpy.ndarray 或 torch.Tensor)
        title: 图标题
        draw_edges: 是否绘制节点之间的边
        use_pred: 是否用预测标签上色（如果 h 已是 logits）
        center_idx: list 或 tensor，表示中心节点索引（例如有标签节点）
    """
    # === 数据准备 ===
    if isinstance(h, torch.Tensor):
        h = h.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    if center_idx is not None and isinstance(center_idx, torch.Tensor):
        center_idx = center_idx.cpu().numpy()

    # === 标签或预测标签选择 ===
    if use_pred and h.shape[1] > 1:
        color_labels = np.argmax(h, axis=1)
        color_title = "Predicted Labels"
    else:
        color_labels = labels
        color_title = "True Labels"

    # === t-SNE降维 ===
    z_2d = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(h)

    # === 绘图 ===
    plt.figure(figsize=(12, 10))

    # 绘制边
    if draw_edges:
        edge_index, _ = from_scipy_sparse_matrix(adj)
        edge_index = edge_index.numpy()
        for (src, dst) in edge_index.T:
            plt.plot([z_2d[src, 0], z_2d[dst, 0]],
                     [z_2d[src, 1], z_2d[dst, 1]],
                     color='lightgray', alpha=0.3, linewidth=0.5, zorder=0)

    # === 普通节点 ===
    all_nodes = np.arange(z_2d.shape[0])
    if center_idx is not None:
        mask_normal = np.ones(len(all_nodes), dtype=bool)
        mask_normal[center_idx] = False
    else:
        mask_normal = np.ones(len(all_nodes), dtype=bool)

    plt.scatter(z_2d[mask_normal, 0], z_2d[mask_normal, 1],
                c=color_labels[mask_normal], cmap="tab10",
                s=25, alpha=0.9, zorder=1,
                edgecolors='k', linewidths=0.2, marker='o')

    # === 中心节点（高亮显示为X形） ===
    if center_idx is not None and len(center_idx) > 0:
        plt.scatter(z_2d[center_idx, 0], z_2d[center_idx, 1],
                    c=color_labels[center_idx], cmap="tab10",
                    s=120, alpha=1.0, zorder=2,
                    edgecolors='black', linewidths=1.0, marker='x')

    # === 其他绘图细节 ===
    plt.title(f"{title} ({color_title})", fontsize=16)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.show()

def visualize_top_consistent_balls(features, labels, adj, balls, target_labels=[0,1,2,3],
                                   min_ball_size=50, save_path=None, font_size=16,
                                   random_seed=42, point_size=150):
    """
    可视化四个类别中一致性高且粒球较大的粒球节点及其边

    Parameters
    ----------
    features : np.ndarray or torch.Tensor, shape (num_nodes, feat_dim)
        节点特征 (这里只用来选择节点，不做降维)
    labels : np.ndarray or torch.Tensor, shape (num_nodes,)
        节点标签
    adj : np.ndarray or torch.Tensor, shape (num_nodes, num_nodes)
        邻接矩阵
    balls : list of list of [idx, prob]
        粒球嵌套列表，每个内部列表是一个粒球 [[idx, prob], ...]
        prob 为硬标签
    target_labels : list[int]
        想要显示的类别列表
    min_ball_size : int
        粒球长度至少大于这个值才考虑
    save_path : str
        保存路径
    font_size : int
        字体大小
    random_seed : int
        随机种子
    point_size : int
        节点大小
    """

    # 转 numpy
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()
    if isinstance(adj, torch.Tensor):
        adj = adj.detach().cpu().numpy()

    rng = np.random.default_rng(random_seed)

    # 定义区域坐标：田字格
    grid_coords = {
        0: (0, 0),  # 左下
        1: (1, 0),  # 右下
        2: (0, 1),  # 左上
        3: (1, 1)   # 右上
    }

    selected_indices = []
    selected_labels = []

    # 对每个类别找一致性最高的粒球
    for t_label in target_labels:
        best_ball = None
        best_consistency = -1
        for ball in balls:
            if len(ball) < min_ball_size:
                continue
            ball_labels = [p for _, p in ball]
            consistency = np.mean([l == t_label for l in ball_labels])
            if consistency > best_consistency:
                best_consistency = consistency
                best_ball = ball
        if best_ball is not None:
            indices = [idx for idx, _ in best_ball]
            selected_indices.extend(indices)
            selected_labels.extend([t_label]*len(indices))

    selected_indices = np.array(selected_indices)
    selected_labels = np.array(selected_labels)

    # 为每个类别生成区域内随机坐标
    all_positions = []
    for t_label in target_labels:
        mask = selected_labels == t_label
        num_nodes = np.sum(mask)
        base_x, base_y = grid_coords[t_label]
        positions = rng.random((num_nodes, 2)) * 0.8 + np.array([base_x, base_y])
        all_positions.append(positions)
    all_positions = np.concatenate(all_positions, axis=0)

    plt.figure(figsize=(8, 8))
    plt.scatter(all_positions[:,0], all_positions[:,1], c=selected_labels, cmap='tab10',
                s=point_size, alpha=0.8, zorder=2)

    # 绘制粒球内部边
    idx_map = {idx:i for i, idx in enumerate(selected_indices)}
    for i_idx in selected_indices:
        for j_idx in selected_indices:
            if adj[i_idx, j_idx] != 0:
                idx_i = idx_map[i_idx]
                idx_j = idx_map[j_idx]
                plt.plot([all_positions[idx_i,0], all_positions[idx_j,0]],
                         [all_positions[idx_i,1], all_positions[idx_j,1]],
                         color='gray', alpha=0.5, linewidth=1.0, zorder=1)

    plt.xticks([])
    plt.yticks([])
    plt.grid(True)
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()