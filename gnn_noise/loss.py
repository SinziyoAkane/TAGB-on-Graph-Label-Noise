# -*- coding: utf-8 -*-
import torch.nn.functional as F
import torch


def contrastive_loss(z, pos_pairs, neg_pairs, margin=0.4):
    sim = lambda a, b: F.cosine_similarity(a, b, dim=0)
    loss = 0.0
    for i, j in pos_pairs:
        loss += F.relu(margin - sim(z[i], z[j]))
    for i, j in neg_pairs:
        loss += F.relu(sim(z[i], z[j]) - margin)
    return loss / (len(pos_pairs) + len(neg_pairs))


def neighbor_pull_push_loss(h, edge_index, idx_labeled, margin=0.3, min_dist=0.05, neg_sample_num=5):
    """
    改进版：邻居拉近 + 非邻居拉远 + 保留最小距离（基于余弦相似度）

    参数:
        h: 节点表示 [N, d]
        edge_index: [2, E]
        idx_labeled: 有标签节点索引 tensor([...])
        margin: 拉远的间隔阈值，越大非邻居越被推开
        min_dist: 拉近时的最小距离(余弦相似度不能太接近1)
        neg_sample_num: 每个标签节点采样的非邻居数量
    返回:
        loss: scalar
    """
    src, dst = edge_index
    N = h.size(0)
    total_loss = 0.0
    count = 0

    for i in idx_labeled.tolist():
        # 找邻居
        mask_src = (src == i)
        mask_dst = (dst == i)
        neighs = torch.cat([dst[mask_src], src[mask_dst]]).unique()

        if len(neighs) == 0:
            continue

        # --- 邻居吸引 ---
        hi = h[i].unsqueeze(0)  # [1, d]
        hj = h[neighs]          # [k, d]
        cos_sim_pos = F.cosine_similarity(hi, hj, dim=1)

        # 惩罚：1 - cos_sim，但不让cos_sim太高（> 1 - min_dist）
        target_sim = 1 - min_dist
        loss_pull = torch.clamp(target_sim - cos_sim_pos, min=0).mean()

        # --- 非邻居排斥 ---
        # 从全体节点中采样非邻居
        all_nodes = torch.arange(N, device=h.device)
        non_neighs = torch.tensor([n for n in all_nodes.tolist() if n not in neighs and n != i], device=h.device)
        if len(non_neighs) > 0:
            neg_idx = non_neighs[torch.randint(0, len(non_neighs), (min(neg_sample_num, len(non_neighs)),))]
            hj_neg = h[neg_idx]
            cos_sim_neg = F.cosine_similarity(hi, hj_neg, dim=1)
            # 惩罚：相似度太高的要拉远
            loss_push = torch.clamp(cos_sim_neg - margin, min=0).mean()
        else:
            loss_push = torch.tensor(0.0, device=h.device)

        total_loss += loss_pull + loss_push
        count += 1

    if count == 0:
        return torch.tensor(0.0, device=h.device)
    return total_loss / count


def neighbor_pull_loss_cosine(h, pos_pairs, neg_pairs=None, margin=0.3):
    """
    邻居与标签节点相互靠近（正样本），非邻居拉远（负样本）
    使用余弦相似度。

    参数：
        h: 节点表示 [N, d]
        pos_pairs: [(i, j)] 邻居节点对
        neg_pairs: [(i, j)] 非邻居节点对（可选）
        margin: 负样本相似度安全边界
    返回：
        loss: scalar
    """
    device = h.device

    # === 正样本: 鼓励靠近 ===
    i_pos = torch.tensor([i for i, _ in pos_pairs], device=device)
    j_pos = torch.tensor([j for _, j in pos_pairs], device=device)
    hi_pos, hj_pos = h[i_pos], h[j_pos]
    cos_pos = F.cosine_similarity(hi_pos, hj_pos, dim=1)
    loss_pos = (1 - cos_pos).mean()  # 相似度越高损失越小

    # === 负样本: 鼓励拉远 ===
    if neg_pairs is not None and len(neg_pairs) > 0:
        i_neg = torch.tensor([i for i, _ in neg_pairs], device=device)
        j_neg = torch.tensor([j for _, j in neg_pairs], device=device)
        hi_neg, hj_neg = h[i_neg], h[j_neg]
        cos_neg = F.cosine_similarity(hi_neg, hj_neg, dim=1)
        loss_neg = F.relu(cos_neg - margin).mean()  # 超过 margin 的惩罚
    else:
        loss_neg = torch.tensor(0.0, device=device)

    # === 总损失 ===
    loss = loss_pos + loss_neg
    return loss
