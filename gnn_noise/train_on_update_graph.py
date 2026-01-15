# -*- coding:utf-8 -*-
from gnn_noise.model.gcn4trainer import *
from dataset import *
from gnn_noise.arguments import parse_args
from model.gcn4update_datasets import gcn4classier
import torch
import logging


if __name__ == '__main__':
    args = parse_args()
    root_logger = logging.getLogger()
    for h in root_logger.handlers:
        root_logger.removeHandler(h)

    log_file = "temp.log"
    logging.basicConfig(filename=log_file,
                        level=logging.INFO,
                        filemode='w',
                        format='%(asctime)s - %(levelname)s - %(message)s')

    print(f"This experiment args: Noise type={args.noise_type} | Noise ratio={args.noise_ratio} | hidden={args.hidden} | "
          f"positive and negative pairs={args.num_pos}, {args.num_neg} | min synonyms={args.min_synonyms} | "
          f"add and delete edge threshold={args.t_low}, {args.t_high}")
    logging.info(
        f"This experiment args: Noise type={args.noise_type} | Noise ratio={args.noise_ratio} | hidden={args.hidden} | "
        f"positive and negative pairs={args.num_pos}, {args.num_neg} | min synonyms={args.min_synonyms} "
        f"| add and delete edge threshold={args.t_low}, {args.t_high}")

    data = MyDataset(root=args.root, name=args.dataset_name, val_size=args.val_size,
                     test_size=args.test_size, noise_ratio=args.noise_ratio)
    labels = data.labels
    idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test

    update_graph = ('./data/' + args.dataset_name + '/update_' + args.dataset_name
                    + '_hidden=' + str(args.hidden) + '_n=' + str(args.num_pos) + str(args.num_neg)
                    + '_minsynonyms=' + str(args.min_synonyms) + '_t=' + str(args.t_low) + '_' + str(args.t_high) + '.npz')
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
    trainer.fit()
