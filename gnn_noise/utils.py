# -*- coding: utf-8 -*-
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import from_scipy_sparse_matrix
import numpy as np
import scipy.sparse as sp
from torch_geometric.utils import add_self_loops
from collections import Counter, defaultdict
from gnn_noise.arguments import parse_args

args = parse_args()


# 调整输入数据
def adjust_data(features, edge_index, labels=None, idx_train=None, idx_val=None, idx_test=None, device='cpu'):
    # adj 转换为 PyG 所需的 edge_index, edge_weight
    edge_index, edge_weight = from_scipy_sparse_matrix(edge_index)
    edge_index, edge_weight = edge_index.to(device), edge_weight.to(torch.float32).to(device)

    # feature 转换为 dense tensor
    if sp.issparse(features):
        features = torch.FloatTensor(features.toarray())
    else:
        features = torch.FloatTensor(np.array(features))
    features = features.to(device)
    if labels is not None:
        labels = torch.LongTensor(labels).to(device)
    if idx_train is not None:
        idx_train = torch.LongTensor(idx_train).to(device)
    if idx_val is not None:
        idx_val = torch.LongTensor(idx_val).to(device)
    if idx_test is not None:
        idx_test = torch.LongTensor(idx_test).to(device)
    if labels is not None:
        return features, edge_index, edge_weight, labels, idx_train, idx_val, idx_test
    else:
        return features, edge_index, edge_weight


# 更新多视图，得到融合拓扑信息和属性信息的新视图
def reconstruct_graph(features, edge_index, edge_weight, center_list, threshold=0.3, device='cpu'):
    """
    在原图基础上加入中心节点，并根据余弦相似度建立新边。

    参数：
    - features: torch.Tensor, [n, m] 节点特征
    - edge_index: torch.LongTensor, [2, l] 原始边索引
    - edge_weight: torch.FloatTensor, [l] 原始边权重
    - center_list: list[torch.Tensor] or list[list[float]]，中心节点特征
    - threshold: float，相似度阈值
    - device: str，设备名

    返回：
    - new_features: [n+c, m]
    - new_edge_index: [2, l + new_edges]
    - new_edge_weight: [l + new_edges]
    """
    features = features.to(device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    n, m = features.shape
    centers = torch.stack([torch.tensor(c, dtype=features.dtype, device=device) for c in center_list])
    c = centers.size(0)

    # 新节点特征拼接
    new_features = torch.cat([features, centers], dim=0)  # [n+c, m]

    # 计算节点与中心节点的余弦相似度
    norm_feat = F.normalize(features, dim=1)
    norm_cent = F.normalize(centers, dim=1)
    cos_sim = torch.matmul(norm_feat, norm_cent.T)  # [n, c]

    # 计算边权重（1 - 余弦相似度）
    new_weights = 1 - cos_sim
    mask = (new_weights <= (1 - threshold))  # 余弦相似度大于阈值才保留

    # 构造新边
    src_nodes, center_nodes = torch.nonzero(mask, as_tuple=True)
    edge_src = src_nodes
    edge_dst = center_nodes + n  # 中心节点的索引偏移
    added_edges = torch.stack([edge_src, edge_dst], dim=0)
    added_weights = new_weights[mask]

    # 对称边（双向）
    added_edges_sym = torch.cat([added_edges, added_edges.flip(0)], dim=1)
    added_weights_sym = torch.cat([added_weights, added_weights], dim=0)

    # 合并原始图边
    new_edge_index = torch.cat([edge_index, added_edges_sym], dim=1)
    new_edge_weight = torch.cat([edge_weight, added_weights_sym], dim=0)

    return new_features, new_edge_index, new_edge_weight


def reconstruct_large_graph(
        features,
        edge_index,
        edge_weight,
        center_list,
        radii_list,
        device="cpu"
):
    """
    在原图基础上加入中心节点，并根据余弦距离与半径建立新边。

    参数：
    - features: torch.Tensor, [n, m] 节点特征
    - edge_index: torch.LongTensor, [2, l] 原始边索引
    - edge_weight: torch.FloatTensor, [l] 原始边权重
    - center_list: list[torch.Tensor] or list[list[float]]，中心节点特征
    - radii_list: list[float]，每个中心节点对应的半径（距离阈值）
    - device: str，设备名

    返回：
    - new_features: [n+c, m]
    - new_edge_index: [2, l + new_edges]
    - new_edge_weight: [l + new_edges]
    """
    features = features.to(device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    n, m = features.shape
    centers = torch.stack([torch.tensor(c, dtype=features.dtype, device=device) for c in center_list])
    radii = torch.tensor(radii_list, dtype=features.dtype, device=device)
    c = centers.size(0)

    # 拼接节点特征
    new_features = torch.cat([features, centers], dim=0)  # [n+c, m]

    # 计算节点与中心节点的余弦相似度
    norm_feat = F.normalize(features, dim=1)
    norm_cent = F.normalize(centers, dim=1)
    cos_sim = torch.matmul(norm_feat, norm_cent.T)  # [n, c]

    # 计算余弦距离 (1 - 相似度)
    dist = 1 - cos_sim  # [n, c]

    # 对每个中心节点判断哪些节点在其半径范围内
    mask = dist <= radii  # 广播比较, [n, c]

    # 构造新边：节点 → 中心节点（索引偏移为 +n）
    src_nodes, center_nodes = torch.nonzero(mask, as_tuple=True)
    edge_src = src_nodes
    edge_dst = center_nodes + n  # 中心节点偏移
    added_edges = torch.stack([edge_src, edge_dst], dim=0)

    # 所有新增边权重为 1
    added_weights = torch.ones(edge_src.size(0), dtype=features.dtype, device=device)

    # 双向边（中心节点 ↔ 普通节点）
    added_edges_sym = torch.cat([added_edges, added_edges.flip(0)], dim=1)
    added_weights_sym = torch.cat([added_weights, added_weights], dim=0)

    # 合并原始边
    new_edge_index = torch.cat([edge_index, added_edges_sym], dim=1)
    new_edge_weight = torch.cat([edge_weight, added_weights_sym], dim=0)

    return new_features, new_edge_index, new_edge_weight


# 计算权重PPR
def compute_ppr_on_weighted_graph(
        features,
        edge_index,
        edge_weight,
        alpha=0.2,
        num_iters=25,
        device=None,
        mode="full",
        sources=None,
        clamp_deg_eps=1e-12,
):
    """
    在加权图上计算 Personalized PageRank (PPR) 相似度。

    参数:
    - new_features: torch.Tensor, [N, d] (仅用于获取 N 和 device，如果为 None 可手动传 device)
    - new_edge_index: torch.LongTensor, [2, E]，边索引 (source row, target col)
    - new_edge_weight: torch.Tensor, [E]，每条边的权重（float）
    - alpha: float, 重启概率（通常 0.1~0.3）
    - num_iters: int, 迭代次数（越大越接近精确解）
    - device: torch.device or None，若 None 则取 new_features.device
    - mode: "full" 或 "sources-only"
        * "full": 计算并返回完整 [N, N] 的 PPR 矩阵 S（注意：内存 O(N^2)）
        * "sources-only": 只计算 sources 列表中源节点对应的 PPR 行（返回 [len(sources), N]）
    - sources: list/1d-tensor of int, 当 mode="sources-only" 时指定要计算的源节点索引
    - clamp_deg_eps: 防止除零的小常数

    返回:
    - 若 mode=="full": 返回 S torch.Tensor, [N, N], dtype=float32, device=device
    - 若 mode=="sources-only": 返回 (sources_tensor, S_rows) 其中:
        sources_tensor: torch.LongTensor shape [k] 源节点索引 (与输入 sources 对齐)
        S_rows: torch.Tensor shape [k, N] 对应每个源节点的 PPR 分布

    算法说明:
    - 构造 P = D^{-1} * W（按行归一化的加权转移矩阵）
    - 用幂级数近似: S = alpha * sum_{t=0}^{T-1} (1-alpha)^t P^t
      以迭代形式计算：current = alpha * I; S += current; current <- (1-alpha) * P @ current
    """

    assert edge_index.dim() == 2 and edge_index.size(0) == 2
    if device is None:
        device = features.device if (features is not None) else torch.device("cpu")

    N = features.size(0)

    # 1) 计算每个节点的出度 (按行) deg[u] = sum_{(u->v)} w_uv
    # 不加自环
    edge_index_self, weights_self = add_self_loops(edge_index, edge_attr=edge_weight, fill_value=1.0, num_nodes=N)
    row = edge_index[0].to(device)
    col = edge_index[1].to(device)
    weights = edge_weight.to(device).to(torch.float32)

    deg = torch.zeros(N, device=device, dtype=torch.float32)
    deg = deg.scatter_add_(0, row, weights)

    # 防止0除法
    deg_safe = torch.clamp(deg, min=clamp_deg_eps)

    # 2) 构造稀疏转移矩阵 P 的非零值: P[u,v] = w_uv / deg[u]
    P_values = weights / deg_safe[row]  # shape [E]
    P = torch.sparse_coo_tensor(torch.stack([row, col], dim=0), P_values, (N, N), device=device)
    P = P.coalesce()

    # 内存/时间提示（仅打印，不中断）
    if mode == "full":
        approx_cost_msg = (
            f"[WARNING] mode='full' will build/iterate dense matrices of size {N}x{N}.\n"
            "This requires O(N^2) memory and O(num_iters * cost(sparse mm dense)) time.\n"
            "If N is large (> ~3000) consider mode='sources-only' with specific sources or top-k."
        )
        if N > 3000:
            print(approx_cost_msg)

    # Helper: sparse P times dense matrix/vector
    # torch.sparse.mm supports (sparse [N,N]) @ (dense [N, K]) -> dense [N, K]
    # and also sparse @ dense_vector [N] (treat as [N,1]) using unsqueeze.

    if mode == "full":
        # --- 计算完整的 S (N x N) ---
        # 初始化
        I = torch.eye(N, device=device, dtype=torch.float32)
        S = alpha * I.clone()  # 累加结果
        current = alpha * I.clone()  # 当前项，初始为 alpha * I

        for it in range(1, num_iters):
            # current <- (1 - alpha) * P @ current
            # P @ current: sparse @ dense (N,N) -> dense (N,N)
            current = (1.0 - alpha) * torch.sparse.mm(P, current)
            S += current
        return S

    elif mode == "sources-only":
        # --- 只计算给定 sources 的 PPR 行，避免构造 N x N 矩阵 ---
        # 实际上只计算聚类中心节点（属性节点）与普通节点之间得相似度就行了，没必要计算节点与节点之间得相似度
        # 属性节点 M 普通节点 N 则计算复杂度O(M*N) M<<N
        if sources is None:
            raise ValueError("mode='sources-only' 时必须传入 sources 列表或张量。")
        if isinstance(sources, (list, tuple)):
            sources_tensor = torch.tensor(sources, dtype=torch.long, device=device)
        else:
            sources_tensor = sources.to(device).long()

        k = sources_tensor.numel()
        # 我们对每个源做向量迭代：current = alpha * e_s，累加 current 到 S_row
        # 这样每步的乘法为 sparse @ dense_vector -> dense_vector，复杂度 O(E)
        S_rows = torch.zeros((k, N), device=device, dtype=torch.float32)

        for idx, s in enumerate(sources_tensor):
            # 初始化 one-hot vector
            current_vec = torch.zeros(N, device=device, dtype=torch.float32)
            current_vec[s] = alpha  # alpha * e_s
            S_row = current_vec.clone()

            for it in range(1, num_iters):
                # next = (1 - alpha) * P @ current_vec
                # torch.sparse.mm expects 2D dense input (N,1) for sparse @ dense -> dense
                next_vec = (1.0 - alpha) * torch.sparse.mm(P, current_vec.unsqueeze(1)).squeeze(1)
                S_row = S_row + next_vec
                current_vec = next_vec

            S_rows[idx] = S_row

        return sources_tensor, S_rows

    else:
        raise ValueError("mode must be 'full' or 'sources-only'.")


# add/delete edge
def update_edges_by_similarity(S, features, edge_index, edge_weight, t_low, t_high):
    device = features.device
    N = features.size(0)

    # 构建已有边集合
    existing_edges = set((int(u), int(v)) for u, v in edge_index.t().tolist())

    add_edges, del_edges = [], []

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            sim = S[i, j]
            if sim < t_low:
                if (i, j) in existing_edges:
                    del_edges.append((i, j))
                # else:
                #     print(f"[低相似无边] 节点 {i}-{j} 没有边")
            elif sim > t_high:
                if (i, j) not in existing_edges:
                    add_edges.append((i, j))
                # else:
                #     print(f"[高相似已有边] 节点 {i}-{j} 已存在边")

    # 删除边
    if del_edges:
        del_set = set(del_edges)
        mask = [(int(u), int(v)) not in del_set for u, v in edge_index.t().tolist()]
        edge_index = edge_index[:, mask]
        edge_weight = edge_weight[mask]
        # for u, v in del_edges:
        #     print(f"[删除边] 节点 {u}-{v}")

    # 添加边
    if add_edges:
        add_idx = torch.tensor(add_edges, device=device).t()
        edge_index = torch.cat([edge_index, add_idx], dim=1)
        edge_weight = torch.cat([edge_weight, torch.ones(len(add_edges), device=device)], dim=0)
        # for u, v in add_edges:
        #     print(f"[添加边] 节点 {u}-{v}")

    print(f"总共删除边: {len(del_edges)}, 总共添加边: {len(add_edges)}")
    logging.info(f"Totally delete edges: {len(del_edges)}, add edges: {len(add_edges)}")
    return features, edge_index, edge_weight


# 粒球内节点预测匹配 带有真实标签，用于分析
# def ablation_match_nodes_to_predictions(results, features, predict_label, ture_label):
#     """
#     results: list of粒球，每个元素是二维数组 shape [num_nodes_in_ball, m]
#     features: 所有节点的特征矩阵 shape [n, m]
#     predict_label: 每个节点的预测概率 shape [n, num_classes]
#     ture_label: 每个节点的真实标签 shape [n]
#     返回:
#         PB: list[list[np.ndarray]] 每个粒球的预测概率集合
#         TB: list[list[int]] 每个粒球的真实标签集合
#     """
#     GB_predict, GB_true = [], []
#
#     for ball in results:
#         ball_pred, ball_true = [], []
#         for feature in ball:
#             feature = feature[1:]
#             # 在 B 中找相同的节点
#             matched = False
#             for i, vec in enumerate(features):
#                 if np.array_equal(np.asarray(feature), vec):
#                     ball_pred.append(predict_label[i])
#                     ball_true.append(ture_label[i])
#                     matched = True
#                     break
#             if not matched:
#                 print(" 未在 features 中找到匹配节点：", feature)
#         GB_predict.append(ball_pred)
#         GB_true.append(ball_true)
#
#     return GB_predict, GB_true
def add_labels_to_nested_list(nested_list, labels):
    """
    将嵌套列表中每个 [idx, prob] 添加对应真实 label

    参数：
        nested_list: list of list of [idx, prob]
            [
                [[idx, prob], [idx, prob], ...],
                [[idx, prob], [idx, prob], ...],
                ...
            ]
        labels: list 或 numpy array, idx 对应的真实 label

    返回：
        new_nested_list: list of list of [idx, prob, label]
            [
                [[idx, prob, label], [idx, prob, label], ...],
                ...
            ]
    """
    new_nested_list = []
    for sublist in nested_list:
        new_sublist = []
        for idx, prob in sublist:
            label = labels[idx]  # 根据 idx 获取真实 label
            new_sublist.append([idx, prob, label])
        new_nested_list.append(new_sublist)
    return new_nested_list


def match_nodes_to_predictions(results, features, predict_label):
    """
    results: list of粒球，每个元素是二维数组 shape [num_nodes_in_ball, m]
    features: 所有节点的特征矩阵 shape [n, m]
    predict_label: 每个节点的预测概率 shape [n, num_classes]
    ture_label: 每个节点的真实标签 shape [n]
    """
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    if isinstance(predict_label, torch.Tensor):
        predict_label = predict_label.detach().cpu().numpy()

    GB_predict = []

    for ball in results:
        ball_pred = []
        for feature in ball:
            feature = feature[1:]
            # 在 B 中找相同的节点
            matched = False
            for i, vec in enumerate(features):
                if np.array_equal(np.asarray(feature), vec):
                    ball_pred.append([i, predict_label[i]])
                    matched = True
                    break
            if not matched:
                print(" 未在 features 中找到匹配节点：", feature)
        GB_predict.append(ball_pred)

    return GB_predict


def match_nodes_to_predictions_fast(results, features, predict_label, round_digits=None, verbose=False):
    """
    高效节点匹配函数（支持重复节点、保证数量一致）

    参数:
        results: list[np.ndarray]
            每个元素为一个粒球，形状 [num_nodes_in_ball, m]
        features: np.ndarray 或 torch.Tensor
            所有节点的特征矩阵 [n, m]
        predict_label: np.ndarray 或 torch.Tensor
            每个节点的预测概率 [n, num_classes]
        round_digits: int, optional
            若特征为浮点型，可指定保留小数位数以避免浮点误差（如 6）
        verbose: bool
            是否打印未匹配节点信息

    返回:
        GB_predict: list[list[[idx, prob]]]
            与原函数完全一致的输出格式
    """

    # ---- 数据准备 ----
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    if isinstance(predict_label, torch.Tensor):
        predict_label = predict_label.detach().cpu().numpy()

    if round_digits is not None:
        features = np.round(features, round_digits)

    # ---- 构建哈希表（支持重复节点）----
    feature_dict = defaultdict(list)
    for i, vec in enumerate(features):
        key = tuple(vec.tolist())
        feature_dict[key].append(i)

    GB_predict = []
    missing = 0

    # ---- 粒球匹配 ----
    for ball_idx, ball in enumerate(results):
        ball_pred = []
        for feature in ball:
            f = feature[1:]  # 去掉第一个元素（假设不是特征维）
            if round_digits is not None:
                f = np.round(f, round_digits)
            key = tuple(f.tolist())

            if key in feature_dict:
                # ⚡ 保留重复节点，每次都取第一个匹配（和原逻辑一致）
                idx = feature_dict[key][0]
                ball_pred.append([idx, predict_label[idx]])
            else:
                missing += 1
                # ⚠️ 保证数量一致，若未匹配成功则补一个空值
                ball_pred.append([None, None])
                if verbose:
                    print(f"⚠️ 粒球 {ball_idx}: 未找到匹配节点 {feature}")
        GB_predict.append(ball_pred)

    if missing > 0:
        print(f"⚠️ 未匹配节点数: {missing} （可能是浮点误差或特征不完全一致）")

    return GB_predict


# 简单判断一下高一致性粒球节点情况
def ablation_analyze_consistency(GB_predict, GB_true, threshold=0.8):
    """
    PB: list[list[np.ndarray]] 每个粒球的预测概率
    TB: list[list[int]] 每个粒球的真实标签
    threshold: 一致性阈值，比如 0.8
    """
    for i, (preds, trues) in enumerate(zip(GB_predict, GB_true)):
        if len(preds) == 0:
            continue

        # 每个节点预测类别
        pred_labels = [int(np.argmax(p)) for p in preds]
        # 找多数类别
        majority_label = max(set(pred_labels), key=pred_labels.count)
        # 一致性
        consistency = pred_labels.count(majority_label) / len(pred_labels)

        # 如果高于阈值，就打印该粒球的统计结果
        if consistency >= threshold:
            print(f"\n 粒球 {i} 一致性 = {consistency:.2f}")
            print(f"预测标签分布:")
            for cls in sorted(set(pred_labels)):
                print(f"  类别 {cls}: {pred_labels.count(cls)} 个")
            print(f"真实标签分布:")
            for cls in sorted(set(trues)):
                print(f"  类别 {cls}: {trues.count(cls)} 个")


# 小图一致性检测
# def analyze_consistency(GB_predict, threshold=0.8, return_soft=False):
#     """
#     分析每个粒球的一致性，并输出高一致性粒球内的节点索引和预测标签。
#
#     参数:
#         GB_predict: list[list[[idx, prob]]]
#             每个粒球的预测结果（包含节点原始索引和预测概率）
#         threshold: float
#             一致性阈值，比如 0.8
#         return_soft: bool
#             是否返回软标签（预测概率向量）
#
#     返回:
#         high_consistent_nodes: list[(idx, label)] 或 list[(idx, prob)]
#             高一致性粒球内的节点索引和标签（硬/软）
#     """
#     high_consistent_nodes = []
#
#     for i, preds in enumerate(GB_predict):
#         if len(preds) == 0:
#             continue
#
#         idxs = [int(p[0]) for p in preds]
#         probs = [p[1] for p in preds]
#
#         # 计算每个节点的硬标签
#         pred_labels = [int(np.argmax(p)) for p in probs]
#         majority_label = max(set(pred_labels), key=pred_labels.count)
#         consistency = pred_labels.count(majority_label) / len(pred_labels)
#         # 满足一致性条件
#         if consistency >= threshold:
#             logging.info(f"Granular ball {i} 's consistency = {consistency:.2f}, number nodes: {len(pred_labels)}")
#
#             # 收集结果
#             if return_soft:
#                 for idx, prob in zip(idxs, probs):
#                     high_consistent_nodes.append((idx, prob))
#             else:
#                 for idx, label in zip(idxs, pred_labels):
#                     high_consistent_nodes.append((idx, label))
#
#     return high_consistent_nodes
def analyze_consistency(GB_predict, threshold=0.8, return_soft=False):
    """
    分析每个粒球的一致性，并输出高一致性粒球内的节点索引和预测标签。

    参数:
        GB_predict: list[list[[idx, prob]]]
            每个粒球的预测结果（包含节点原始索引和预测概率）
        threshold: float
            一致性阈值，比如 0.8
        return_soft: bool
            是否返回软标签（预测概率向量）

    返回:
        high_consistent_nodes: list[(idx, label)] 或 list[(idx, prob)]
            高一致性粒球内的节点索引和标签（硬/软）
    """
    high_consistent_nodes = []
    t = []

    for i, preds in enumerate(GB_predict):
        if len(preds) == 0:
            continue

        idxs = [int(p[0]) for p in preds]
        probs = [p[1] for p in preds]

        # 计算每个节点的硬标签
        pred_labels = [int(np.argmax(p)) for p in probs]
        majority_label = max(set(pred_labels), key=pred_labels.count)
        number_nodes = len(pred_labels)
        consistency = pred_labels.count(majority_label) / number_nodes
        t.append(consistency)

        nodes_threshold = int(args.min_synonyms / 3) if args.min_synonyms > 51 else 0
        # 满足一致性条件
        if consistency >= threshold and number_nodes > nodes_threshold:
            logging.info(f"Granular ball {i} 's consistency = {consistency:.2f}, number nodes: {len(pred_labels)}")

            # 收集结果
            if return_soft:
                for idx, prob in zip(idxs, probs):
                    high_consistent_nodes.append((idx, prob))
            else:
                for idx, label in zip(idxs, pred_labels):
                    if label == majority_label:
                        high_consistent_nodes.append((idx, label))
                    # high_consistent_nodes.append((idx, majority_label))

    # ======== 去重逻辑 ========
    if not return_soft:
        label_dict = defaultdict(set)
        for idx, label in high_consistent_nodes:
            label_dict[idx].add(label)

        # 保留 label 唯一的 idx
        cleaned_nodes = [(idx, list(labels)[0]) for idx, labels in label_dict.items() if len(labels) == 1]
        high_consistent_nodes = cleaned_nodes

    else:
        # 如果是软标签模式，用 idx 去重，保留第一次出现的
        seen = set()
        cleaned_nodes = []
        for idx, prob in high_consistent_nodes:
            if idx not in seen:
                cleaned_nodes.append((idx, prob))
                seen.add(idx)
        high_consistent_nodes = cleaned_nodes

    return high_consistent_nodes, sum(t) / len(t)


# 识别指定节点的邻居节点(多跳关系)
# 输入idx, adj 返回 [(idx, nidx),(idx, nidx),(idx, nidx),....]
def get_multi_hop_neighbors_batch(features, edge_index, target_nodes, hops=1, sim=False, sim_threshold=0.7):
    """
    批量获取目标节点的多跳邻居节点（可选相似度筛选）

    参数:
        edge_index: [2, num_edges] 图的边信息
        target_nodes: list 或 torch.Tensor，目标节点索引
        features: [num_nodes, feature_dim] 节点特征
        hops: int，多跳范围
        sim: bool, 是否对2跳以上节点计算余弦相似度筛选
        sim_threshold: float，相似度阈值

    返回:
        result: list，每个元素为 (目标节点, 其邻居集合)
    """
    if not torch.is_tensor(target_nodes):
        target_nodes = torch.tensor(target_nodes, dtype=torch.long)
    if target_nodes.dim() == 0:
        target_nodes = target_nodes.unsqueeze(0)

    src, dst = edge_index
    result = []

    for node in target_nodes.tolist():
        neighbors = set([node])
        current_frontier = set([node])

        for hop in range(1, hops + 1):
            next_frontier = set()
            for n in current_frontier:
                nbrs = dst[src == n].tolist() + src[dst == n].tolist()
                next_frontier.update(nbrs)

            new_nodes = next_frontier - neighbors

            # 多跳节点启用相似度筛选
            if sim and hop > 1 and len(new_nodes) > 0:
                target_feat = F.normalize(features[node:node + 1], dim=-1)  # [1, dim]
                candidate_feats = F.normalize(features[list(new_nodes)], dim=-1)
                sim_scores = torch.mm(candidate_feats, target_feat.T).squeeze(1)
                filtered_nodes = [list(new_nodes)[i] for i, s in enumerate(sim_scores) if s >= sim_threshold]
                new_nodes = set(filtered_nodes)

            current_frontier = new_nodes
            neighbors.update(new_nodes)

        neighbors.discard(node)  # 不包含自身
        result.append((node, neighbors))

    return result


def detect_noise_nodes(out, labeled, neighbors_list, n=5, m=0.8):
    """
    检测噪声节点

    参数:
        out: [num_nodes, num_classes] 模型预测概率
        target_nodes: list, 目标节点列表
        labeled: list 或 torch.Tensor, 真实标签（含噪声）
        neighbors_list: [(target_node, neighbors_set), ...]
        n: int, 邻居节点数量阈值
        m: float, 邻居标签占比阈值

    返回:
        noise_nodes: list, 被标记为噪声的目标节点
    """
    noise_nodes = []
    noise_label = []

    # 将预测概率转为预测标签
    pred_labels = torch.argmax(out, dim=1)

    for node, neighbors in neighbors_list:
        neighbors = list(neighbors)
        # 邻居太少 -> 跳过（不参与识别）
        if len(neighbors) < n:
            continue

        # 获取邻居的预测标签
        nbr_idx = torch.tensor(neighbors, dtype=torch.long)
        nbr_labels = pred_labels[nbr_idx].tolist()

        # 统计邻居标签占比
        nbr_count = Counter(nbr_labels)
        nbr_total = len(nbr_labels)
        nbr_ratio = {k: v / nbr_total for k, v in nbr_count.items()}

        # 找出占比最高的类别
        max_cls, max_ratio = max(nbr_ratio.items(), key=lambda x: x[1])

        # 获取目标节点的真实标签
        true_label = labeled[node]  # 不再使用 .item()

        # 若邻居标签高占比且与真实标签不同 → 判为噪声
        if max_ratio >= m and max_cls != true_label:
            noise_nodes.append(node)
            noise_label.append(max_cls)

    return noise_nodes, noise_label


def noise_detection_stats(pred_noise, true_noise):
    """
    统计预测噪声节点与真实噪声节点的重合情况

    参数:
        pred_noise: list，预测的噪声节点索引
        true_noise: list，真实的噪声节点索引

    返回:
        correct_num: int，预测正确的噪声节点数
        recall: float，预测正确的噪声节点占真实噪声节点的比例
        precision: float，预测正确的噪声节点占预测噪声节点的比例
    """
    pred_set = set(pred_noise)
    true_set = set(true_noise)

    correct_set = pred_set & true_set  # 交集
    correct_num = len(correct_set)

    recall = correct_num / len(true_set) if len(true_set) > 0 else 0.0
    precision = correct_num / len(pred_set) if len(pred_set) > 0 else 0.0

    return correct_num, recall, precision


def update_training_set(train_idx, label, update_nodes, noise_nodes):
    """
    根据高置信度节点与噪声节点，动态更新训练集

    参数：
        train_idx: list[int] 原训练集索引
        label: np.ndarray or list[int] 全部节点的标签（包括未用节点）
        update_nodes: list[(idx, label)] 置信度高的节点
        noise_nodes: list[int] 识别出的噪声节点

    返回：
        clean_train_idx: np.ndarray 更新后的训练集索引（去噪后 + 加伪标签）
        pseudo_idx: np.ndarray 新加入的高置信度节点索引（供单独计算loss）
        label: tensor 返回标签，其中pseudo_idx的标签已经被修改为其预测标签
    """
    train_idx = np.array(train_idx)
    if isinstance(label, torch.Tensor):
        label = label.detach().cpu().numpy()
    else:
        label = np.array(label)

    # ---- 1. remove noisy nodes ----
    mask = np.isin(train_idx, noise_nodes, invert=True)
    clean_train_idx = train_idx[mask]

    # ---- 2. add high cons nodes ----
    update_idx = np.array([x[0] for x in update_nodes])
    update_labels = np.array([x[1] for x in update_nodes])

    # ---- 3. find idx which not in train idx ----
    # not_exist_mask = ~np.isin(update_idx, clean_train_idx)
    # pseudo_idx = update_idx[not_exist_mask]
    # pseudo_labels = update_labels[not_exist_mask]
    pseudo_idx = update_idx
    pseudo_labels = update_labels

    # ---- 4. if pseudo_idx not none, update label with pseudo_labels, else update label with pseudo_labels totally----
    # if len(pseudo_idx):
    #     if len(update_idx) != 0:
    #         label[update_idx] = update_labels
    # else:
    #     label[pseudo_idx] = pseudo_labels

    label[pseudo_idx] = pseudo_labels
    label = torch.LongTensor(label).to("cuda:0")

    # add pseudo label into label directly
    # label[update_idx] = update_labels
    # label = torch.LongTensor(label).to("cuda:0")
    clean_train_idx = np.concatenate([clean_train_idx, pseudo_idx])

    return clean_train_idx, pseudo_idx, label


def evaluate_predictions(pred_list, true_labels):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
    """
    将预测列表和真实标签结合，生成混淆矩阵和各类指标

    参数：
        pred_list: list of (idx, predicted_label)
        true_labels: list 或 np.array，idx 对应真实标签

    返回：
        combined_list: list of [idx, predicted_label, true_label]
        cm_df: pandas.DataFrame, 混淆矩阵
        metrics_df: pandas.DataFrame, Precision / Recall / F1 / Support
        acc: float, 总体准确率
    """
    true_labels = true_labels.cpu().numpy()

    combined_list = []
    y_true = []
    y_pred = []

    for idx, pred_label in pred_list:
        true_label = true_labels[idx]
        combined_list.append([idx, pred_label, true_label])
        y_true.append(true_label)
        y_pred.append(pred_label)

    # 所有类别
    labels = sorted(list(set(y_true + y_pred)))

    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    # Precision / Recall / F1 per class
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    metrics_df = pd.DataFrame({
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'Support': support
    }, index=labels)

    # 总体准确率
    acc = sum(1 for _, p, t in combined_list if p == t) / len(combined_list)

    return combined_list, cm_df, metrics_df, acc


import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def visualize_granular_balls_labels(features, labels, GB_predict, method='tsne', title="Granular Ball Visualization"):
    """
    可视化粒球节点及其中心节点，中心节点高亮，粒球内部节点按真实标签上色
    （不绘制粒球内部节点与中心节点的连线）

    Parameters
    ----------
    features : torch.Tensor or np.ndarray, shape (num_nodes_total, feat_dim)
        节点特征，包括普通节点和中心节点
    labels : torch.Tensor or np.ndarray, shape (num_normal_nodes,)
        普通节点标签
    GB_predict : list of list
        粒球预测结果，每个粒球 [[idx, true_label], ...]
    method : str
        降维方法，'tsne' 或 'pca'
    title : str
        图标题
    """
    # 转 CPU + numpy
    if torch.is_tensor(features):
        features = features.detach().cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()

    num_center_nodes = features.shape[0] - labels.shape[0]
    full_labels = np.concatenate([labels, -1 * np.ones(num_center_nodes)])  # 中心节点标签为 -1

    # 降维
    if features.shape[1] > 2:
        if method.lower() == 'tsne':
            reducer = TSNE(n_components=2, random_state=42)
        elif method.lower() == 'pca':
            reducer = PCA(n_components=2)
        else:
            raise ValueError("method must be 'tsne' or 'pca'")
        features_2d = reducer.fit_transform(features)
    else:
        features_2d = features

    plt.figure(figsize=(10, 8))

    # 绘制普通节点（有标签，但不在粒球里的）
    mask_normal = full_labels != -1
    plt.scatter(features_2d[mask_normal, 0], features_2d[mask_normal, 1],
                c=full_labels[mask_normal], cmap='tab10', s=50, alpha=0.5, label='Normal nodes')

    # 绘制中心节点（features 后 num_center_nodes 行）
    mask_center = full_labels == -1
    plt.scatter(features_2d[mask_center, 0], features_2d[mask_center, 1],
                c='red', marker='*', s=250, edgecolors='black', label='Center nodes')

    # 绘制粒球内部节点（按真实标签上色，不绘制连线）
    for gb in GB_predict:
        if len(gb) == 0:
            continue
        idx_nodes = [item[0] for item in gb]
        node_labels = [item[1] for item in gb]
        plt.scatter(features_2d[idx_nodes, 0], features_2d[idx_nodes, 1],
                    c=node_labels, cmap='tab10', s=100, alpha=0.8, edgecolors='k')

    plt.legend()
    plt.grid(True)
    plt.show()


def visualize_nodes_cuda_auto(features, labels, method='tsne', save_path="temp.png", font_size=24):
    """
    可视化节点（不绘制中心节点），支持 CUDA Tensor，整体字体放大

    Parameters
    ----------
    features : torch.Tensor or np.ndarray, shape (num_nodes_total, feat_dim)
        节点特征向量，包括普通节点和中心节点
    labels : torch.Tensor or np.ndarray, shape (num_normal_nodes,)
        普通节点标签，有标签节点用整数
    method : str, optional
        降维方法，'tsne' 或 'pca'
    title : str, optional
        图标题
    font_size : int, optional
        字体大小
    """
    # 转 CPU + numpy
    if torch.is_tensor(features):
        features = features.detach().cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()

    features = np.array(features)
    labels = np.array(labels)

    # 自动计算中心节点数量
    if features.shape[0] != labels.shape[0]:
        num_center_nodes = features.shape[0] - labels.shape[0]

        # 只保留普通节点
        features_normal = features[:labels.shape[0]]
        labels_normal = labels
    else:
        features_normal = features
        labels_normal = labels

    # 降维
    if features.shape[1] > 2:
        if method.lower() == 'tsne':
            reducer = TSNE(n_components=2, random_state=42)
        elif method.lower() == 'pca':
            reducer = PCA(n_components=2)
        else:
            raise ValueError("method must be 'tsne' or 'pca'")
        features_2d = reducer.fit_transform(features_normal)
    else:
        features_2d = features_normal

    plt.figure(figsize=(8, 6))

    # 绘制普通节点
    plt.scatter(features_2d[:, 0], features_2d[:, 1],
                c=labels_normal, cmap='tab10', s=50, alpha=0.7)

    # 设置字体大小
    plt.xticks([])
    plt.yticks([])
    plt.legend([])
    plt.grid(False)
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    # 保存或显示
    if save_path is not None:
        if save_path.endswith('.png'):
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(save_path, bbox_inches='tight')
    plt.show()


import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from collections import Counter


def visualize_highest_confidence_ball(nested_list, features, labels, edge_index,
                                      method='tsne', save_path="highest_ball.png", font_size=24):
    """
    可视化嵌套列表中置信度最高的粒球，并绘制其内部节点及边

    Parameters
    ----------
    nested_list : list of list of [idx, prob]
        嵌套列表，每个子列表包含 [节点索引, 标签或概率]
    features : torch.Tensor or np.ndarray, shape (num_nodes, feat_dim)
        节点特征向量
    labels : torch.Tensor or np.ndarray, shape (num_nodes,)
        节点标签
    edge_index : torch.Tensor or np.ndarray, shape (2, num_edges)
        图的边索引
    method : str
        降维方法 'tsne' 或 'pca'
    save_path : str
        图片保存路径
    font_size : int
        字体大小
    """
    # 转 numpy
    if torch.is_tensor(features):
        features = features.detach().cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()
    if torch.is_tensor(edge_index):
        edge_index = edge_index.detach().cpu().numpy()

    features = np.array(features)
    labels = np.array(labels)
    edge_index = np.array(edge_index)

    # 计算每个子列表的“置信度”，这里用多数标签比例作为置信度
    ball_confidences = []
    for sublist in nested_list:
        if len(sublist) == 0:
            ball_confidences.append(0)
            continue
        idxs = [item[0] for item in sublist]
        lbls = labels[idxs]
        most_common = Counter(lbls).most_common(1)[0][1]  # 最高频次数
        confidence = most_common / len(sublist)  # 比例作为置信度
        ball_confidences.append(confidence)

    # 选出置信度最高的粒球
    max_idx = np.argmax(ball_confidences)
    top_ball = nested_list[max_idx]
    top_indices = [item[0] for item in top_ball]
    top_indices = top_indices[:50]
    features_top = features[top_indices]
    labels_top = labels[top_indices]

    # 降维
    if features.shape[1] > 2:
        if method.lower() == 'tsne':
            reducer = TSNE(n_components=2, random_state=42)
        elif method.lower() == 'pca':
            reducer = PCA(n_components=2)
        else:
            raise ValueError("method must be 'tsne' or 'pca'")
        features_2d = reducer.fit_transform(features_top)
    else:
        features_2d = features_top

    plt.figure(figsize=(8, 6))

    # 绘制粒球内节点间的边
    for i, j in edge_index.T:
        if i in top_indices and j in top_indices:
            idx_i = top_indices.index(i)
            idx_j = top_indices.index(j)
            plt.plot([features_2d[idx_i, 0], features_2d[idx_j, 0]],
                     [features_2d[idx_i, 1], features_2d[idx_j, 1]],
                     color='gray', alpha=0.5, linewidth=0.7)

    # 绘制节点
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1],
                          c=labels_top, cmap='tab10', s=50, alpha=0.7)

    plt.xticks(fontsize=font_size)
    plt.yticks(fontsize=font_size)
    plt.legend(*scatter.legend_elements(), fontsize=font_size)
    plt.grid(True)

    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()
    return top_indices

def float_type(x):
    x = float(x)
    if x > 0.6:
        raise argparse.ArgumentTypeError("sim_threshold must be <= 0.6")
    return x

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


def visualize_label_nodes(features, labels, edge_index, target_label, num_nodes_to_show=10,
                          method='tsne', save_path=None, font_size=16, random_seed=42):
    """
    可视化指定标签的随机节点及它们之间的边

    Parameters
    ----------
    features : torch.Tensor or np.ndarray, shape (num_nodes, feat_dim)
        节点特征
    labels : torch.Tensor or np.ndarray, shape (num_nodes,)
        节点标签
    edge_index : torch.Tensor or np.ndarray, shape (2, num_edges)
        图的边
    target_label : int
        想要可视化的节点类别
    num_nodes_to_show : int
        随机选择节点数量
    method : str
        降维方法 'tsne' 或 'pca'
    save_path : str
        图片保存路径
    font_size : int
        字体大小
    random_seed : int
        随机种子，保证每次随机一致
    """
    # 转 numpy
    if torch.is_tensor(features):
        features = features.detach().cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()
    if torch.is_tensor(edge_index):
        edge_index = edge_index.detach().cpu().numpy()

    # 找出指定类别节点索引
    candidate_indices = np.where(labels == target_label)[0]

    # 如果节点数少于 num_nodes_to_show，则全选
    num_nodes = min(num_nodes_to_show, len(candidate_indices))

    # 随机选择节点
    rng = np.random.default_rng(random_seed)
    selected_indices = rng.choice(candidate_indices, size=num_nodes, replace=False)

    # 取特征和标签
    features_sel = features[selected_indices]
    labels_sel = labels[selected_indices]

    # 降维
    if features_sel.shape[1] > 2:
        if method.lower() == 'tsne':
            # 自动设置 perplexity 防止报错
            perplexity = min(30, max(2, num_nodes - 1))
            reducer = TSNE(n_components=2, random_state=random_seed, perplexity=perplexity)
        elif method.lower() == 'pca':
            reducer = PCA(n_components=2)
        else:
            raise ValueError("method must be 'tsne' or 'pca'")
        features_2d = reducer.fit_transform(features_sel)
    else:
        features_2d = features_sel

    plt.figure(figsize=(6, 6))

    # 绘制节点
    # plt.scatter(features_2d[:, 0], features_2d[:, 1],
    #             c=labels_sel, cmap='tab10', s=100, edgecolors='k', alpha=0.8,
    #             label=f'Class {target_label}')
    plt.scatter(features_2d[:, 0], features_2d[:, 1],
                c=labels_sel, cmap='tab10', s=50, alpha=0.7)

    # 绘制节点间边（只画子集内部边）
    for i, j in edge_index.T:
        if i in selected_indices and j in selected_indices:
            idx_i = np.where(selected_indices == i)[0][0]
            idx_j = np.where(selected_indices == j)[0][0]
            plt.plot([features_2d[idx_i, 0], features_2d[idx_j, 0]],
                     [features_2d[idx_i, 1], features_2d[idx_j, 1]],
                     color='gray', alpha=0.6, linewidth=1.0)

    plt.xticks(fontsize=font_size)
    plt.yticks(fontsize=font_size)
    plt.legend(fontsize=font_size)
    plt.grid(True)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()


def visualize_multi_label_nodes(features, labels, edge_index, target_labels, num_nodes_per_label=10,
                                method='tsne', save_path=None, font_size=16, random_seed=42):
    """
    可视化多个类别的随机节点及它们之间的边

    Parameters
    ----------
    features : torch.Tensor or np.ndarray, shape (num_nodes, feat_dim)
        节点特征
    labels : torch.Tensor or np.ndarray, shape (num_nodes,)
        节点标签
    edge_index : torch.Tensor or np.ndarray, shape (2, num_edges)
        图的边
    target_labels : list[int]
        想要可视化的类别列表
    num_nodes_per_label : int
        每个类别随机选择节点数量
    method : str
        降维方法 'tsne' 或 'pca'
    save_path : str
        图片保存路径
    font_size : int
        字体大小
    random_seed : int
        随机种子
    """
    # 转 numpy
    if torch.is_tensor(features):
        features = features.detach().cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()
    if torch.is_tensor(edge_index):
        edge_index = edge_index.detach().cpu().numpy()

    rng = np.random.default_rng(random_seed)

    # 用于存放所有选择节点
    all_selected_indices = []
    all_selected_labels = []

    # 遍历每个类别，随机选择节点
    for t_label in target_labels:
        candidate_indices = np.where(labels == t_label)[0]
        num_nodes = min(num_nodes_per_label, len(candidate_indices))
        selected = rng.choice(candidate_indices, size=num_nodes, replace=False)
        all_selected_indices.append(selected)
        all_selected_labels.append(np.full(len(selected), t_label))

    # 合并所有类别
    all_selected_indices = np.concatenate(all_selected_indices)
    all_selected_labels = np.concatenate(all_selected_labels)

    features_sel = features[all_selected_indices]

    # 降维
    num_samples = features_sel.shape[0]
    if features_sel.shape[1] > 2:
        if method.lower() == 'tsne':
            perplexity = min(30, max(2, num_samples - 1))
            reducer = TSNE(n_components=2, random_state=random_seed, perplexity=perplexity)
        elif method.lower() == 'pca':
            reducer = PCA(n_components=2)
        else:
            raise ValueError("method must be 'tsne' or 'pca'")
        features_2d = reducer.fit_transform(features_sel)
    else:
        features_2d = features_sel

    plt.figure(figsize=(8, 6))

    # 绘制节点
    plt.scatter(features_2d[:, 0], features_2d[:, 1],
                c=all_selected_labels, cmap='tab10', s=80, alpha=0.8)

    # 绘制内部边（选择节点之间的边）
    for i, j in edge_index.T:
        if i in all_selected_indices and j in all_selected_indices:
            idx_i = np.where(all_selected_indices == i)[0][0]
            idx_j = np.where(all_selected_indices == j)[0][0]
            plt.plot([features_2d[idx_i, 0], features_2d[idx_j, 0]],
                     [features_2d[idx_i, 1], features_2d[idx_j, 1]],
                     color='gray', alpha=0.5, linewidth=1.0)

    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()


import torch
import numpy as np
import matplotlib.pyplot as plt


# def visualize_labels_in_grid(features, labels, edge_index, target_labels, num_nodes_per_label=20,
#                              save_path=None, font_size=16, random_seed=42):
#     """
#     将多个类别节点显示在一张图的四个区域（田字格），并绘制它们之间的边
#
#     Parameters
#     ----------
#     features : np.ndarray or torch.Tensor, shape (num_nodes, feat_dim)
#         节点特征 (这里只用来选择节点，不做降维)
#     labels : np.ndarray or torch.Tensor, shape (num_nodes,)
#         节点标签
#     edge_index : np.ndarray or torch.Tensor, shape (2, num_edges)
#         图的边
#     target_labels : list[int]
#         想要显示的类别列表，最多 4 类
#     num_nodes_per_label : int
#         每类随机选择节点数量
#     save_path : str
#         保存路径
#     font_size : int
#         字体大小
#     random_seed : int
#         随机种子
#     """
#     # 转 numpy
#     if torch.is_tensor(features):
#         features = features.detach().cpu().numpy()
#     if torch.is_tensor(labels):
#         labels = labels.detach().cpu().numpy()
#     if torch.is_tensor(edge_index):
#         edge_index = edge_index.detach().cpu().numpy()
#
#     rng = np.random.default_rng(random_seed)
#
#     # 定义区域坐标：田字格
#     grid_coords = {
#         0: (0, 0),   # 左下
#         1: (1, 0),   # 右下
#         2: (0, 1),   # 左上
#         3: (1, 1)    # 右上
#     }
#
#     all_selected_indices = []
#     all_selected_labels = []
#     all_positions = []
#
#     for i, t_label in enumerate(target_labels):
#         candidate_indices = np.where(labels == t_label)[0]
#         num_nodes = min(num_nodes_per_label, len(candidate_indices))
#         selected = rng.choice(candidate_indices, size=num_nodes, replace=False)
#
#         # 生成区域内随机坐标 (0.1-0.9 范围内)
#         base_x, base_y = grid_coords[i]
#         positions = rng.random((num_nodes, 2)) * 0.8 + np.array([base_x, base_y])
#
#         all_selected_indices.append(selected)
#         all_selected_labels.append(np.full(num_nodes, t_label))
#         all_positions.append(positions)
#
#     all_selected_indices = np.concatenate(all_selected_indices)
#     all_selected_labels = np.concatenate(all_selected_labels)
#     all_positions = np.concatenate(all_positions)
#
#     plt.figure(figsize=(8, 8))
#
#     # 绘制节点
#     plt.scatter(all_positions[:, 0], all_positions[:, 1],
#                 c=all_selected_labels, cmap='tab10', s=80, alpha=0.8, zorder=2)
#
#     # 绘制内部边（仅连接选择节点之间的边）
#     for i, j in edge_index.T:
#         if i in all_selected_indices and j in all_selected_indices:
#             idx_i = np.where(all_selected_indices == i)[0][0]
#             idx_j = np.where(all_selected_indices == j)[0][0]
#             plt.plot([all_positions[idx_i, 0], all_positions[idx_j, 0]],
#                      [all_positions[idx_i, 1], all_positions[idx_j, 1]],
#                      color='gray', alpha=0.5, linewidth=1.0, zorder=1)
#
#     plt.xticks([])
#     plt.yticks([])
#     plt.grid(False)
#     plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
#     if save_path is not None:
#         plt.savefig(save_path, bbox_inches='tight')
#     plt.show()


def visualize_nodes_cuda_auto(features, labels, method='tsne', title="Node Visualization", font_size=24, save_path=None):
    """
    可视化节点（不绘制中心节点），支持 CUDA Tensor，整体字体放大，并可保存图片

    Parameters
    ----------
    features : torch.Tensor or np.ndarray, shape (num_nodes_total, feat_dim)
        节点特征向量，包括普通节点和中心节点
    labels : torch.Tensor or np.ndarray, shape (num_normal_nodes,)
        普通节点标签，有标签节点用整数
    method : str, optional
        降维方法，'tsne' 或 'pca'
    title : str, optional
        图标题
    font_size : int, optional
        字体大小
    save_path : str, optional
        图片保存路径，例如 'fig.png'，如果为 None 则不保存
    """
    # 转 CPU + numpy
    if torch.is_tensor(features):
        features = features.detach().cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()

    features = np.array(features)
    labels = np.array(labels)

    # 自动计算中心节点数量
    num_center_nodes = features.shape[0] - labels.shape[0]

    # 只保留普通节点
    features_normal = features[:labels.shape[0]]
    labels_normal = labels

    # 降维
    if features.shape[1] > 2:
        if method.lower() == 'tsne':
            reducer = TSNE(n_components=2, random_state=42)
        elif method.lower() == 'pca':
            reducer = PCA(n_components=2)
        else:
            raise ValueError("method must be 'tsne' or 'pca'")
        features_2d = reducer.fit_transform(features_normal)
    else:
        features_2d = features_normal

    plt.figure(figsize=(8, 6))

    # 绘制普通节点
    plt.scatter(features_2d[:, 0], features_2d[:, 1],
                c=labels_normal, cmap='tab10', s=50, alpha=0.7)

    # 设置字体大小
    # plt.title(title, fontsize=font_size + 2)
    plt.xticks(fontsize=font_size)
    plt.yticks(fontsize=font_size)
    plt.legend(fontsize=font_size)
    plt.grid(True)

    # 保存或显示
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()
# def visualize_labels_in_grid(features, labels, edge_index, target_labels, num_nodes_per_label=20,
#                              save_path=None, font_size=16, random_seed=42, point_size=None):
#     """
#     将多个类别节点显示在一张图的四个区域（田字格），放大点并显示网格
#
#     Parameters
#     ----------
#     features : np.ndarray or torch.Tensor, shape (num_nodes, feat_dim)
#         节点特征 (这里只用来选择节点，不做降维)
#     labels : np.ndarray or torch.Tensor, shape (num_nodes,)
#         节点标签
#     edge_index : np.ndarray or torch.Tensor, shape (2, num_edges)
#         图的边
#     target_labels : list[int]
#         想要显示的类别列表，最多 4 类
#     num_nodes_per_label : int
#         每类随机选择节点数量
#     save_path : str
#         保存路径
#     font_size : int
#         字体大小
#     random_seed : int
#         随机种子
#     point_size : int
#         散点大小
#     """
#     # 转 numpy
#     if torch.is_tensor(features):
#         features = features.detach().cpu().numpy()
#     if torch.is_tensor(labels):
#         labels = labels.detach().cpu().numpy()
#     if torch.is_tensor(edge_index):
#         edge_index = edge_index.detach().cpu().numpy()
#
#     rng = np.random.default_rng(random_seed)
#
#     # 定义区域坐标：田字格
#     grid_coords = {
#         0: (0, 0),   # 左下
#         1: (1, 0),   # 右下
#         2: (0, 1),   # 左上
#         3: (1, 1)    # 右上
#     }
#
#     all_selected_indices = []
#     all_selected_labels = []
#     all_positions = []
#
#     for i, t_label in enumerate(target_labels):
#         candidate_indices = np.where(labels == t_label)[0]
#         num_nodes = min(num_nodes_per_label, len(candidate_indices))
#         selected = rng.choice(candidate_indices, size=num_nodes, replace=False)
#
#         # 生成区域内随机坐标 (0.1-0.9 范围内)
#         base_x, base_y = grid_coords[i]
#         positions = rng.random((num_nodes, 2)) * 0.8 + np.array([base_x, base_y])
#
#         all_selected_indices.append(selected)
#         all_selected_labels.append(np.full(num_nodes, t_label))
#         all_positions.append(positions)
#
#     all_selected_indices = np.concatenate(all_selected_indices)
#     all_selected_labels = np.concatenate(all_selected_labels)
#     all_positions = np.concatenate(all_positions)
#
#     plt.figure(figsize=(8, 8))
#
#     # 绘制节点
#     plt.scatter(all_positions[:, 0], all_positions[:, 1],
#                 c=all_selected_labels, cmap='tab10', s=point_size, alpha=0.8, zorder=2)
#
#     # 绘制内部边（仅连接选择节点之间的边）
#     for i, j in edge_index.T:
#         if i in all_selected_indices and j in all_selected_indices:
#             idx_i = np.where(all_selected_indices == i)[0][0]
#             idx_j = np.where(all_selected_indices == j)[0][0]
#             plt.plot([all_positions[idx_i, 0], all_positions[idx_j, 0]],
#                      [all_positions[idx_i, 1], all_positions[idx_j, 1]],
#                      color='gray', alpha=0.5, linewidth=1.0, zorder=1)
#
#     plt.xticks([])
#     plt.yticks([])
#     plt.grid(True)  # 显示网格
#     plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
#     if save_path is not None:
#         plt.savefig(save_path, bbox_inches='tight')
#     plt.show()


def visualize_labels_in_adj(features, labels, adj, target_labels, num_nodes_per_label=20,
                            save_path=None, font_size=16, random_seed=42, point_size=150):
    """
    将多个类别节点显示在一张图的四个区域（田字格），放大点并显示网格
    支持邻接矩阵 (adj) 输入

    Parameters
    ----------
    features : np.ndarray or torch.Tensor, shape (num_nodes, feat_dim)
        节点特征 (这里只用来选择节点，不做降维)
    labels : np.ndarray or torch.Tensor, shape (num_nodes,)
        节点标签
    adj : np.ndarray or torch.Tensor, shape (num_nodes, num_nodes)
        邻接矩阵
    target_labels : list[int]
        想要显示的类别列表，最多 4 类
    num_nodes_per_label : int
        每类随机选择节点数量
    save_path : str
        保存路径
    font_size : int
        字体大小
    random_seed : int
        随机种子
    point_size : int
        散点大小
    """
    # 转 numpy
    if torch.is_tensor(features):
        features = features.detach().cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()
    if torch.is_tensor(adj):
        adj = adj.detach().cpu().numpy()

    rng = np.random.default_rng(random_seed)

    # 定义区域坐标：田字格
    grid_coords = {
        0: (0, 0),  # 左下
        1: (1, 0),  # 右下
        2: (0, 1),  # 左上
        3: (1, 1)  # 右上
    }

    all_selected_indices = []
    all_selected_labels = []
    all_positions = []

    for i, t_label in enumerate(target_labels):
        candidate_indices = np.where(labels == t_label)[0]
        num_nodes = min(num_nodes_per_label, len(candidate_indices))
        selected = rng.choice(candidate_indices, size=num_nodes, replace=False)

        # 生成区域内随机坐标 (0.1-0.9 范围内)
        base_x, base_y = grid_coords[i]
        positions = rng.random((num_nodes, 2)) * 0.8 + np.array([base_x, base_y])

        all_selected_indices.append(selected)
        all_selected_labels.append(np.full(num_nodes, t_label))
        all_positions.append(positions)

    all_selected_indices = np.concatenate(all_selected_indices)
    all_selected_labels = np.concatenate(all_selected_labels)
    all_positions = np.concatenate(all_positions)

    plt.figure(figsize=(8, 8))

    # 绘制节点
    # plt.scatter(all_positions[:, 0], all_positions[:, 1],
    #             c=all_selected_labels, cmap='tab10', s=point_size, alpha=0.8, zorder=2)

    # 绘制内部边（仅连接选择节点之间的边）
    for i_idx in all_selected_indices:
        for j_idx in all_selected_indices:
            if adj[i_idx, j_idx] != 0:  # 有边才画
                idx_i = np.where(all_selected_indices == i_idx)[0][0]
                idx_j = np.where(all_selected_indices == j_idx)[0][0]
                plt.plot([all_positions[idx_i, 0], all_positions[idx_j, 0]],
                         [all_positions[idx_i, 1], all_positions[idx_j, 1]],
                         color='gray', alpha=0.5, linewidth=1.0, zorder=1)
    # 绘制节点
    plt.scatter(all_positions[:, 0], all_positions[:, 1],
                c=all_selected_labels, cmap='tab10', s=point_size, alpha=1.0, zorder=5)

    plt.xticks([])
    plt.yticks([])
    plt.grid(True)  # 显示网格
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


def visualize_labels_in_grid_attr_clean_edges(features, labels, edge_index, target_labels,
                                              num_nodes_per_label=20, save_path=None,
                                              font_size=16, random_seed=42, point_size=120):
    """
    可视化普通节点 + 属性节点（红色五角星）
    属性节点放置在每个类别中心，只绘制连接本类别节点的边

    Parameters
    ----------
    features : np.ndarray or torch.Tensor, shape (num_nodes_total, feat_dim)
        节点特征，前 len(labels) 个是普通节点，后面是属性节点
    labels : np.ndarray or torch.Tensor, shape (num_nodes,)
        普通节点标签
    edge_index : np.ndarray or torch.Tensor, shape (2, num_edges)
        图的边
    target_labels : list[int]
        想要显示的类别列表，最多 4 类
    num_nodes_per_label : int
        每类随机选择节点数量
    save_path : str
        保存路径
    font_size : int
        字体大小
    random_seed : int
        随机种子
    point_size : int
        散点大小
    """
    if torch.is_tensor(features):
        features = features.detach().cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()
    if torch.is_tensor(edge_index):
        edge_index = edge_index.detach().cpu().numpy()

    rng = np.random.default_rng(random_seed)

    num_nodes = len(labels)
    num_total_nodes = features.shape[0]

    # 属性节点索引
    attr_indices = np.arange(num_nodes, num_total_nodes)
    # 我们只选4个属性节点
    num_attr_nodes = min(4, len(attr_indices))
    attr_selected = rng.choice(attr_indices, size=num_attr_nodes, replace=False)

    # 定义四个类别区域中心点
    grid_coords = {
        0: (0.4, 0.4),  # 左下
        1: (1.4, 0.4),  # 右下
        2: (0.4, 1.4),  # 左上
        3: (1.4, 1.4)  # 右上
    }
    label_to_region = {label: i for i, label in enumerate(target_labels)}

    all_selected_indices = []
    all_selected_labels = []
    all_positions = []

    # 普通节点
    for i, t_label in enumerate(target_labels):
        candidate_indices = np.where(labels == t_label)[0]
        num_sel = min(num_nodes_per_label, len(candidate_indices))
        selected = rng.choice(candidate_indices, size=num_sel, replace=False)

        base_x, base_y = grid_coords[i]
        positions = rng.random((num_sel, 2)) * 0.8 + np.array([base_x - 0.4, base_y - 0.4])

        all_selected_indices.append(selected)
        all_selected_labels.append(np.full(num_sel, t_label))
        all_positions.append(positions)

    all_selected_indices = np.concatenate(all_selected_indices)
    all_selected_labels = np.concatenate(all_selected_labels)
    all_positions = np.concatenate(all_positions)

    # 为每类选择一个属性节点放到中心
    attr_positions = []
    attr_idx_list = []
    for i, region_idx in enumerate(range(len(target_labels))):
        # 找与该类节点连接最多的属性节点
        class_nodes = np.where(labels == target_labels[region_idx])[0]
        max_count = -1
        selected_attr = None
        for a_idx in attr_selected:
            neighbors = edge_index[1][edge_index[0] == a_idx]
            # 只统计该类节点的邻居
            count = np.sum(np.isin(neighbors, class_nodes))
            if count > max_count:
                max_count = count
                selected_attr = a_idx
        if selected_attr is None:
            continue
        # 放在区域中心
        center_x, center_y = grid_coords[region_idx]
        attr_positions.append([center_x, center_y])
        attr_idx_list.append(selected_attr)
        # 移除已选择属性节点
        attr_selected = attr_selected[attr_selected != selected_attr]

    if len(attr_positions) > 0:
        attr_positions = np.stack(attr_positions, axis=0)
        all_selected_indices = np.concatenate([all_selected_indices, np.array(attr_idx_list)])
        all_selected_labels = np.concatenate([all_selected_labels, -np.ones(len(attr_idx_list))])
        all_positions = np.concatenate([all_positions, attr_positions])

    plt.figure(figsize=(8, 8))

    # 普通节点
    mask_normal = all_selected_labels != -1
    plt.scatter(all_positions[mask_normal, 0], all_positions[mask_normal, 1],
                c=all_selected_labels[mask_normal], cmap='tab10', s=point_size, alpha=0.8, zorder=2)

    # 属性节点
    mask_attr = all_selected_labels == -1
    if np.any(mask_attr):
        plt.scatter(all_positions[mask_attr, 0], all_positions[mask_attr, 1],
                    c='red', marker='*', s=point_size * 1.2, alpha=1.0, zorder=3, label='Attribute Node')

    # 绘制内部边
    idx_map = {idx: i for i, idx in enumerate(all_selected_indices)}
    # 为属性节点构建类别映射
    attr_to_class = {attr_idx: target_labels[i] for i, attr_idx in enumerate(attr_idx_list)}

    for i, j in edge_index.T:
        if i in idx_map and j in idx_map:
            # 如果 i 是属性节点，则只连接本类别节点
            if i in attr_to_class and j < num_nodes and labels[j] != attr_to_class[i]:
                continue
            # 如果 j 是属性节点，则只连接本类别节点
            if j in attr_to_class and i < num_nodes and labels[i] != attr_to_class[j]:
                continue
            idx_i = idx_map[i]
            idx_j = idx_map[j]
            plt.plot([all_positions[idx_i, 0], all_positions[idx_j, 0]],
                     [all_positions[idx_i, 1], all_positions[idx_j, 1]],
                     color='gray', alpha=0.5, linewidth=1.0, zorder=1)

    plt.xticks([])
    plt.yticks([])
    plt.grid(True)
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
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
    plt.scatter(all_positions[:, 0], all_positions[:, 1], c=selected_labels, cmap='tab10',
                s=point_size, alpha=0.8, zorder=2)

    plt.xticks([])
    plt.yticks([])
    plt.grid(True)
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()
