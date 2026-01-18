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
    src, dst = edge_index
    N = h.size(0)
    total_loss = 0.0
    count = 0

    for i in idx_labeled.tolist():
     
        mask_src = (src == i)
        mask_dst = (dst == i)
        neighs = torch.cat([dst[mask_src], src[mask_dst]]).unique()

        if len(neighs) == 0:
            continue

   
        hi = h[i].unsqueeze(0)  # [1, d]
        hj = h[neighs]          # [k, d]
        cos_sim_pos = F.cosine_similarity(hi, hj, dim=1)

      
        target_sim = 1 - min_dist
        loss_pull = torch.clamp(target_sim - cos_sim_pos, min=0).mean()

      
        all_nodes = torch.arange(N, device=h.device)
        non_neighs = torch.tensor([n for n in all_nodes.tolist() if n not in neighs and n != i], device=h.device)
        if len(non_neighs) > 0:
            neg_idx = non_neighs[torch.randint(0, len(non_neighs), (min(neg_sample_num, len(non_neighs)),))]
            hj_neg = h[neg_idx]
            cos_sim_neg = F.cosine_similarity(hi, hj_neg, dim=1)
          
            loss_push = torch.clamp(cos_sim_neg - margin, min=0).mean()
        else:
            loss_push = torch.tensor(0.0, device=h.device)

        total_loss += loss_pull + loss_push
        count += 1

    if count == 0:
        return torch.tensor(0.0, device=h.device)
    return total_loss / count


def neighbor_pull_loss_cosine(h, pos_pairs, neg_pairs=None, margin=0.3):

    device = h.device


    i_pos = torch.tensor([i for i, _ in pos_pairs], device=device)
    j_pos = torch.tensor([j for _, j in pos_pairs], device=device)
    hi_pos, hj_pos = h[i_pos], h[j_pos]
    cos_pos = F.cosine_similarity(hi_pos, hj_pos, dim=1)
    loss_pos = (1 - cos_pos).mean()  


    if neg_pairs is not None and len(neg_pairs) > 0:
        i_neg = torch.tensor([i for i, _ in neg_pairs], device=device)
        j_neg = torch.tensor([j for _, j in neg_pairs], device=device)
        hi_neg, hj_neg = h[i_neg], h[j_neg]
        cos_neg = F.cosine_similarity(hi_neg, hj_neg, dim=1)
        loss_neg = F.relu(cos_neg - margin).mean()  # 超过 margin 的惩罚
    else:
        loss_neg = torch.tensor(0.0, device=device)


    loss = loss_pos + loss_neg
    return loss

