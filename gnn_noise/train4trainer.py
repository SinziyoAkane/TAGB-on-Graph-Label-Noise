# -*- coding:utf-8 -*-
from gnn_noise.model.gcn4trainer import *
from dataset import *
from gnn_noise.arguments import parse_args
from model.gcn4update_datasets import gcn4classier
import torch
import logging
from utils import *


def get_unique_logfile(args):
    log_dir = f'./log/train/{args.dataset_name}'
    os.makedirs(log_dir, exist_ok=True)

    base_name = (
        f'noise_type={args.noise_type}_noise_ratio={args.noise_ratio}_hidden={args.hidden}_n={args.num_pos}{args.num_neg}'
        f'_minsynonyms={args.min_synonyms}_t={args.t_low}_{args.t_high}.log')

    max_runs = 10000000
    i = 1
    while True:
        log_file = os.path.join(log_dir, f'{i}-{base_name}')
        if not os.path.exists(log_file):
            return log_file
        i += 1
        if i > max_runs:
            raise RuntimeError(f"exceed max experiments {max_runs}")


if __name__ == '__main__':
    args = parse_args()

    # 日志
    # 清理已有 handlers
    root_logger = logging.getLogger()
    for h in root_logger.handlers:
        root_logger.removeHandler(h)

    log_file = get_unique_logfile(args)
    logging.basicConfig(filename=log_file,
                        level=logging.INFO,
                        filemode='w',
                        format='%(asctime)s - %(levelname)s - %(message)s')

    print(
        f"This experiment args: Noise type={args.noise_type} | Noise ratio={args.noise_ratio} | hidden={args.hidden} | "
        f"positive and negative pairs={args.num_pos}, {args.num_neg} | min synonyms={args.min_synonyms} | "
        f"add and delete edge threshold={args.t_low}, {args.t_high}")
    logging.info(
        f"This experiment args: Noise type={args.noise_type} | Noise ratio={args.noise_ratio} | hidden={args.hidden} | "
        f"positive and negative pairs={args.num_pos}, {args.num_neg} | min synonyms={args.min_synonyms} "
        f"| add and delete edge threshold={args.t_low}, {args.t_high}")

    data = MyDataset(root=args.root, name=args.dataset_name, val_size=args.val_size,
                     test_size=args.test_size, noise_ratio=args.noise_ratio)
    data8 = MyDataset(root=args.root, name=args.dataset_name, val_size=args.val_size,
                     test_size=args.test_size, noise_ratio=0)
    true_label = data8.labels
    features_ori, adj, labels = data.features, data.adj, data.labels
    features_ori = features_ori.toarray()
    idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test

    # 加载优化图
    update_graph = ('./data/' + args.dataset_name + '/update_' + args.dataset_name
                    + '_hidden=' + str(args.hidden) + '_n=' + str(args.num_pos) + str(args.num_neg)
                    + '_minsynonyms=' + str(args.min_synonyms) + '_t=' + str(args.t_low) + '_' + str(
                args.t_high) + '.npz')
    features, edge_index, edge_weight = load_graph_npz(update_graph, device='cuda:0')
    labels = torch.LongTensor(labels).to("cuda:0")

    # update train datasets
    update_model = gcn4classier(
        nfeat=features.shape[1],
        nhid=args.hidden,
        nclass=labels.max() + 1,
        dropout=args.dropout,
        device=args.device
    )
    # detect noise nodes
    detect_model = gcn4classier(
        nfeat=features.shape[1],
        nhid=args.hidden,
        nclass=labels.max() + 1,
        dropout=args.dropout,
        device=args.device
    )

    trainer = Trainer(update_model=update_model, detect_model=detect_model, features=features, edge_index=edge_index,
                      edge_weight=edge_weight, labels=labels, idx_train=idx_train, idx_val=idx_val, idx_test=idx_test,
                      device=args.device)
    # 训练
    trainer.fit()

    save_path = args.dataset_name + "_after_train_nodes.pdf"
    f = trainer.update_model(features, edge_index, edge_weight)
    visualize_nodes_cuda_auto(f, true_label, method='tsne', save_path=save_path)
