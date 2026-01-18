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


def adjust_data(features, edge_index, labels=None, idx_train=None, idx_val=None, idx_test=None, device='cpu'):
    edge_index, edge_weight = from_scipy_sparse_matrix(edge_index)
    edge_index, edge_weight = edge_index.to(device), edge_weight.to(torch.float32).to(device)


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



def reconstruct_graph(features, edge_index, edge_weight, center_list, threshold=0.3, device='cpu'):

    features = features.to(device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    n, m = features.shape
    centers = torch.stack([torch.tensor(c, dtype=features.dtype, device=device) for c in center_list])
    c = centers.size(0)


    new_features = torch.cat([features, centers], dim=0)  # [n+c, m]


    norm_feat = F.normalize(features, dim=1)
    norm_cent = F.normalize(centers, dim=1)
    cos_sim = torch.matmul(norm_feat, norm_cent.T)  # [n, c]


    new_weights = 1 - cos_sim
    mask = (new_weights <= (1 - threshold))  


    src_nodes, center_nodes = torch.nonzero(mask, as_tuple=True)
    edge_src = src_nodes
    edge_dst = center_nodes + n  
    added_edges = torch.stack([edge_src, edge_dst], dim=0)
    added_weights = new_weights[mask]

  
    added_edges_sym = torch.cat([added_edges, added_edges.flip(0)], dim=1)
    added_weights_sym = torch.cat([added_weights, added_weights], dim=0)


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

    features = features.to(device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    n, m = features.shape
    centers = torch.stack([torch.tensor(c, dtype=features.dtype, device=device) for c in center_list])
    radii = torch.tensor(radii_list, dtype=features.dtype, device=device)
    c = centers.size(0)


    new_features = torch.cat([features, centers], dim=0)  # [n+c, m]


    norm_feat = F.normalize(features, dim=1)
    norm_cent = F.normalize(centers, dim=1)
    cos_sim = torch.matmul(norm_feat, norm_cent.T)  # [n, c]


    dist = 1 - cos_sim  # [n, c]


    mask = dist <= radii  # 广播比较, [n, c]


    src_nodes, center_nodes = torch.nonzero(mask, as_tuple=True)
    edge_src = src_nodes
    edge_dst = center_nodes + n  
    added_edges = torch.stack([edge_src, edge_dst], dim=0)


    added_weights = torch.ones(edge_src.size(0), dtype=features.dtype, device=device)


    added_edges_sym = torch.cat([added_edges, added_edges.flip(0)], dim=1)
    added_weights_sym = torch.cat([added_weights, added_weights], dim=0)


    new_edge_index = torch.cat([edge_index, added_edges_sym], dim=1)
    new_edge_weight = torch.cat([edge_weight, added_weights_sym], dim=0)

    return new_features, new_edge_index, new_edge_weight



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
    

    assert edge_index.dim() == 2 and edge_index.size(0) == 2
    if device is None:
        device = features.device if (features is not None) else torch.device("cpu")

    N = features.size(0)

  
    edge_index_self, weights_self = add_self_loops(edge_index, edge_attr=edge_weight, fill_value=1.0, num_nodes=N)
    row = edge_index[0].to(device)
    col = edge_index[1].to(device)
    weights = edge_weight.to(device).to(torch.float32)

    deg = torch.zeros(N, device=device, dtype=torch.float32)
    deg = deg.scatter_add_(0, row, weights)

   
    deg_safe = torch.clamp(deg, min=clamp_deg_eps)

   
    P_values = weights / deg_safe[row]  # shape [E]
    P = torch.sparse_coo_tensor(torch.stack([row, col], dim=0), P_values, (N, N), device=device)
    P = P.coalesce()

  
    if mode == "full":
        approx_cost_msg = (
            f"[WARNING] mode='full' will build/iterate dense matrices of size {N}x{N}.\n"
            "This requires O(N^2) memory and O(num_iters * cost(sparse mm dense)) time.\n"
            "If N is large (> ~3000) consider mode='sources-only' with specific sources or top-k."
        )
        if N > 3000:
            print(approx_cost_msg)

  

    if mode == "full":

        I = torch.eye(N, device=device, dtype=torch.float32)
        S = alpha * I.clone()  
        current = alpha * I.clone()  
        for it in range(1, num_iters):
            # current <- (1 - alpha) * P @ current
            # P @ current: sparse @ dense (N,N) -> dense (N,N)
            current = (1.0 - alpha) * torch.sparse.mm(P, current)
            S += current
        return S

    elif mode == "sources-only":
       
        if sources is None:
            raise ValueError("mode='sources-only'")
        if isinstance(sources, (list, tuple)):
            sources_tensor = torch.tensor(sources, dtype=torch.long, device=device)
        else:
            sources_tensor = sources.to(device).long()

        k = sources_tensor.numel()
       
        S_rows = torch.zeros((k, N), device=device, dtype=torch.float32)

        for idx, s in enumerate(sources_tensor):
          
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
              
            elif sim > t_high:
                if (i, j) not in existing_edges:
                    add_edges.append((i, j))
                


    if del_edges:
        del_set = set(del_edges)
        mask = [(int(u), int(v)) not in del_set for u, v in edge_index.t().tolist()]
        edge_index = edge_index[:, mask]
        edge_weight = edge_weight[mask]



    if add_edges:
        add_idx = torch.tensor(add_edges, device=device).t()
        edge_index = torch.cat([edge_index, add_idx], dim=1)
        edge_weight = torch.cat([edge_weight, torch.ones(len(add_edges), device=device)], dim=0)

  
    logging.info(f"Totally delete edges: {len(del_edges)}, add edges: {len(add_edges)}")
    return features, edge_index, edge_weight



def add_labels_to_nested_list(nested_list, labels):
   
    new_nested_list = []
    for sublist in nested_list:
        new_sublist = []
        for idx, prob in sublist:
            label = labels[idx]  
            new_sublist.append([idx, prob, label])
        new_nested_list.append(new_sublist)
    return new_nested_list


def match_nodes_to_predictions(results, features, predict_label):
   
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    if isinstance(predict_label, torch.Tensor):
        predict_label = predict_label.detach().cpu().numpy()

    GB_predict = []

    for ball in results:
        ball_pred = []
        for feature in ball:
            feature = feature[1:]
          
            matched = False
            for i, vec in enumerate(features):
                if np.array_equal(np.asarray(feature), vec):
                    ball_pred.append([i, predict_label[i]])
                    matched = True
                    break
            if not matched:
                print("features", feature)
        GB_predict.append(ball_pred)

    return GB_predict





def analyze_consistency(GB_predict, threshold=0.8, return_soft=False):
   
    high_consistent_nodes = []
    t = []

    for i, preds in enumerate(GB_predict):
        if len(preds) == 0:
            continue

        idxs = [int(p[0]) for p in preds]
        probs = [p[1] for p in preds]

      
        pred_labels = [int(np.argmax(p)) for p in probs]
        majority_label = max(set(pred_labels), key=pred_labels.count)
        number_nodes = len(pred_labels)
        consistency = pred_labels.count(majority_label) / number_nodes
        t.append(consistency)

        nodes_threshold = int(args.min_synonyms / 3) if args.min_synonyms > 51 else 0
     
        if consistency >= threshold and number_nodes > nodes_threshold:
            logging.info(f"Granular ball {i} 's consistency = {consistency:.2f}, number nodes: {len(pred_labels)}")

           
            if return_soft:
                for idx, prob in zip(idxs, probs):
                    high_consistent_nodes.append((idx, prob))
            else:
                for idx, label in zip(idxs, pred_labels):
                    if label == majority_label:
                        high_consistent_nodes.append((idx, label))
                    # high_consistent_nodes.append((idx, majority_label))


    if not return_soft:
        label_dict = defaultdict(set)
        for idx, label in high_consistent_nodes:
            label_dict[idx].add(label)


        cleaned_nodes = [(idx, list(labels)[0]) for idx, labels in label_dict.items() if len(labels) == 1]
        high_consistent_nodes = cleaned_nodes

    else:

        seen = set()
        cleaned_nodes = []
        for idx, prob in high_consistent_nodes:
            if idx not in seen:
                cleaned_nodes.append((idx, prob))
                seen.add(idx)
        high_consistent_nodes = cleaned_nodes

    return high_consistent_nodes, sum(t) / len(t)



def get_multi_hop_neighbors_batch(features, edge_index, target_nodes, hops=1, sim=False, sim_threshold=0.7):
   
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

         
            if sim and hop > 1 and len(new_nodes) > 0:
                target_feat = F.normalize(features[node:node + 1], dim=-1)  # [1, dim]
                candidate_feats = F.normalize(features[list(new_nodes)], dim=-1)
                sim_scores = torch.mm(candidate_feats, target_feat.T).squeeze(1)
                filtered_nodes = [list(new_nodes)[i] for i, s in enumerate(sim_scores) if s >= sim_threshold]
                new_nodes = set(filtered_nodes)

            current_frontier = new_nodes
            neighbors.update(new_nodes)

        neighbors.discard(node)
        result.append((node, neighbors))

    return result


def detect_noise_nodes(out, labeled, neighbors_list, n=5, m=0.8):
   
    noise_nodes = []
    noise_label = []


    pred_labels = torch.argmax(out, dim=1)

    for node, neighbors in neighbors_list:
        neighbors = list(neighbors)

        if len(neighbors) < n:
            continue


        nbr_idx = torch.tensor(neighbors, dtype=torch.long)
        nbr_labels = pred_labels[nbr_idx].tolist()


        nbr_count = Counter(nbr_labels)
        nbr_total = len(nbr_labels)
        nbr_ratio = {k: v / nbr_total for k, v in nbr_count.items()}


        max_cls, max_ratio = max(nbr_ratio.items(), key=lambda x: x[1])


        true_label = labeled[node]  

        if max_ratio >= m and max_cls != true_label:
            noise_nodes.append(node)
            noise_label.append(max_cls)

    return noise_nodes, noise_label




def update_training_set(train_idx, label, update_nodes, noise_nodes):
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
