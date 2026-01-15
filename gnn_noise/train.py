# -*- coding: utf-8 -*-
import torch
from deeprobust.graph.data import Dataset
from dataset import *
from gnn_noise.arguments import parse_args
from model.GCNEncoder import GCNEncoder
from visualization import *
from utils import *
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.utils import from_scipy_sparse_matrix
from tqdm import tqdm
import HyperBallCluster
import logging

if __name__ == '__main__':
    args = parse_args()

    root_logger = logging.getLogger()
    for h in root_logger.handlers:
        root_logger.removeHandler(h)
    log_file = ('./log/encode/' + args.dataset_name + '/hidden=' + str(args.hidden) + '_n='
                + str(args.num_pos) + str(args.num_neg) + '_minsynonyms=' + str(args.min_synonyms)
                + '_t=' + str(args.t_low) + '_' + str(args.t_high) + '.log')
    logging.basicConfig(filename=log_file,
                        level=logging.INFO,
                        filemode='w',
                        format='%(asctime)s - %(levelname)s - %(message)s')
    logging.info(f"This experiment args: hidden={args.hidden} | positive and negative pairs={args.num_pos}, {args.num_neg}"
                 f" | min synonyms={args.min_synonyms} | add and delete edge threshold={args.t_low}, {args.t_high}")
    print(
        f"This experiment args: hidden={args.hidden} | positive and negative pairs={args.num_pos}, {args.num_neg}"
        f" | min synonyms={args.min_synonyms} | add and delete edge threshold={args.t_low}, {args.t_high}")


    data = MyDataset(root=args.root, name=args.dataset_name, val_size=args.val_size,
                     test_size=args.test_size, noise_ratio=0)
    features, adj, labels = data.features, data.adj, data.labels
    idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test

    model = GCNEncoder(
        nfeat=data.features.shape[1],
        nhid=args.hidden,
        dropout=args.dropout,
        device=args.device
    )
    model.fit(
        features=features,
        adj=adj,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.contrast_epochs,
        verbose=True
    )

    # ./weight/encode/contrast-hidden64-n=55.pth
    weight_path = ('./weight/encode/' + args.dataset_name + '-contrast-hidden='
                   + str(args.hidden) + "-n=" + str(args.num_pos) + str(args.num_neg) + '.pth')
    model.load_state_dict(torch.load(weight_path, map_location=args.device))
    features, edge_index, edge_weight = adjust_data(features=features, edge_index=adj, device=args.device)
    model.eval()
    with torch.no_grad():
        update_features = model(features, edge_index, edge_weight)

    save_path = ('./figures/encode/' + args.dataset_name + '-contrast-hidden='
                 + str(args.hidden) + "-n=" + str(args.num_pos) + str(args.num_neg) + '.png')
    visualize_node_embeddings(update_features, adj, labels, title="My GNN Embedding", draw_edges=True, save_path=save_path)

    # visualize_node_embeddings_labeled(h, adj, labels, center_idx=idx_train, title="My GNN Embedding Nodes", draw_edges=True)

    # 粒球聚类
    results, centers = HyperBallCluster.main(update_features, args.min_synonyms)
    center_list, radii_list = HyperBallCluster.compute_ball_radii(results, centers)
    # .data/cora/balls_cora_hidden=64_n=55_minsynonyms=50.npz
    balls_file = ('./data/' + args.dataset_name + '/balls_' + args.dataset_name
                  + '_hidden=' + str(args.hidden) + '_n=' + str(args.num_pos) + str(args.num_neg)
                  + '_minsynonyms=' + str(args.min_synonyms) + '.npz')
    np.savez(
        balls_file,
        results=np.array(results, dtype=object),  # 存列表要用 dtype=object
        center_list=np.array(center_list, dtype=object),
        radii_list=np.array(radii_list)
    )
    logging.info(f"Clustering completed, generating {len(centers)} particle spheres | save ball file in {balls_file}")
    print(f"Clustering completed, generating {len(centers)} particle spheres | save ball file in {balls_file}")

    new_features, new_edge_index, new_edge_weight = (
        reconstruct_large_graph(update_features, edge_index, edge_weight, center_list, radii_list=radii_list))

    if args.dataset_name in ["pubmed", "wikics", "coauthor_cs", "dblp"]:
        update_features, update_edge_index, update_edge_weight = new_features, new_edge_index, new_edge_weight
        save_update_graph = ('./data/' + args.dataset_name + '/update_' + args.dataset_name
                             + '_hidden=' + str(args.hidden) + '_n=' + str(args.num_pos) + str(args.num_neg)
                             + '_minsynonyms=' + str(args.min_synonyms)
                             + '_t=' + str(args.t_low) + '_' + str(args.t_high) + '.npz')
        save_graph_npz(save_update_graph, update_features, update_edge_index, update_edge_weight)
        logging.info(f"Update graph save in {save_update_graph}")
    else:
        S = compute_ppr_on_weighted_graph(new_features, new_edge_index, new_edge_weight)
        update_features, update_edge_index, update_edge_weight \
            = update_edges_by_similarity(S, new_features, new_edge_index, new_edge_weight, args.t_low, args.t_high)

        # .data/cora/update_cora_hidden=64_n=55_minsynonyms=50_t=001_03.npz
        save_update_graph = ('./data/' + args.dataset_name + '/update_' + args.dataset_name
                             + '_hidden=' + str(args.hidden) + '_n=' + str(args.num_pos) + str(args.num_neg)
                             + '_minsynonyms=' + str(args.min_synonyms)
                             + '_t=' + str(args.t_low) + '_' + str(args.t_high) + '.npz')
        save_graph_npz(save_update_graph, update_features, update_edge_index, update_edge_weight)
        logging.info(f"Update graph save in {save_update_graph}")

    a, b, c = load_graph_npz("./data/cora/update_cora.npz", device='cpu')


