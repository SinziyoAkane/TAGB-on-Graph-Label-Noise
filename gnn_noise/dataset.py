import os
import os.path as osp
import urllib.request
import numpy as np
import scipy.sparse as sp
import torch
import pickle as pkl
import networkx as nx
import sys
import json
from gnn_noise.arguments import parse_args

args = parse_args()


class MyDataset:

    def __init__(self, root, name='cora', seed=42, val_size=0.1, test_size=0.8, noise_ratio=0.0):
        self.root = osp.expanduser(osp.normpath(root))
        self.name = name.lower()
        self.seed = seed
        self.val_size = val_size
        self.test_size = test_size
        self.noise_ratio = noise_ratio

        assert self.name in ['cora', 'citeseer', 'pubmed', 'wikics', 'coauthor_cs', 'dblp'], \
            "only cora/citeseer/pubmed/wikics/coauthor_cs"
        assert args.noise_ratio <= 0.6, \
            f"sim_threshold must be <= 0.6, but got {args.sim_threshold}"

        self.data_file = osp.join(self.root, self.name, f"{self.name}.npz")
        # self.data_file = osp.join(self.root, f'{self.name}.npz')
        self.url = f'https://raw.githubusercontent.com/danielzuegner/gnn-meta-attack/master/data/{self.name}.npz'

        if self.name == "pubmed":
            self.adj, self.features, self.labels = self.load_pubmed()
            self.idx_train, self.idx_val, self.idx_test = self.train_val_test_split()
            if self.noise_ratio > 0:
                self.idx_noise = self.add_label_noise()
        elif self.name == "wikics":
            self.adj, self.features, self.labels = self.load_wikics()
            self.idx_train, self.idx_val, self.idx_test = self.train_val_test_split()
            if self.noise_ratio > 0:
                self.idx_noise = self.add_label_noise()
        elif self.name == "coauthor_cs":
            self.adj, self.features, self.labels = self.load_coauthor_cs()
            self.idx_train, self.idx_val, self.idx_test = self.train_val_test_split()
            if self.noise_ratio > 0:
                self.idx_noise = self.add_label_noise()

        elif self.name == "dblp":
            self.adj, self.features, self.labels = self.load_dblp()
            self.idx_train, self.idx_val, self.idx_test = self.train_val_test_split()
            if self.noise_ratio > 0:
                self.idx_noise = self.add_label_noise()
        else:
            self.adj, self.features, self.labels = self.load_data()

            self.idx_train, self.idx_val, self.idx_test = self.train_val_test_split()

            if self.noise_ratio > 0:
                self.idx_noise = self.add_label_noise()


    def load_data(self):
        if not osp.exists(self.data_file):
            self.download_npz()

        adj, features, labels = self._load_npz(self.data_file)

        adj = adj + adj.T
        adj[adj > 1] = 1

        lcc = self.largest_connected_components(adj)
        adj = adj[lcc][:, lcc]
        features = features[lcc]
        labels = labels[lcc]

        adj.setdiag(0)
        adj = adj.astype('float32').tocsr()
        adj.eliminate_zeros()
        print(f"load {self.name} datasets, totally {features.shape[0]} nodes")
        return adj, features, labels

    def download_npz(self):
        os.makedirs(self.root, exist_ok=True)
        print(f"Downloading {self.name} from {self.url} ...")
        urllib.request.urlretrieve(self.url, self.data_file)
        print("Download finished!")

    def _load_npz(self, file_name):
        with np.load(file_name) as loader:
            adj = sp.csr_matrix((loader['adj_data'], loader['adj_indices'], loader['adj_indptr']),
                                shape=loader['adj_shape'])
            if 'attr_data' in loader:
                features = sp.csr_matrix((loader['attr_data'], loader['attr_indices'], loader['attr_indptr']),
                                         shape=loader['attr_shape'])
            else:
                features = sp.eye(adj.shape[0])
            labels = loader['labels']
        features = sp.csr_matrix(features, dtype=np.float32)
        labels = np.array(labels)
        print(
            f"{self.name} loaded: {features.shape[0]} nodes, {features.shape[1]} features, {len(np.unique(labels))} classes.")
        return adj, features, labels

    # load pubmed
    def load_pubmed(self):
        dataset = 'pubmed'
        names = ['x', 'y', 'tx', 'ty', 'allx', 'ally', 'graph']
        objects = []

        os.makedirs(self.root, exist_ok=True)

        for name in names:
            filename = osp.join(self.root, self.name, f"ind.{dataset}.{name}")
            if not osp.exists(filename):
                self.download_pubmed(name)
            with open(filename, 'rb') as f:
                if sys.version_info > (3, 0):
                    objects.append(pkl.load(f, encoding='latin1'))
                else:
                    objects.append(pkl.load(f))

        x, y, tx, ty, allx, ally, graph = tuple(objects)

        # test index
        test_idx_file = osp.join(self.root, self.name, f"ind.{dataset}.test.index")
        if not osp.exists(test_idx_file):
            self.download_pubmed("test.index")

        test_idx_reorder = self.parse_index_file(test_idx_file)
        test_idx_range = np.sort(test_idx_reorder)

        features = sp.vstack((allx, tx)).tolil()
        features[test_idx_reorder, :] = features[test_idx_range, :]

        adj = nx.adjacency_matrix(nx.from_dict_of_lists(graph))

        labels = np.vstack((ally, ty))
        labels[test_idx_reorder, :] = labels[test_idx_range, :]
        labels = np.where(labels)[1]

        print(
            f"PubMed loaded: {features.shape[0]} nodes, {features.shape[1]} features, {len(np.unique(labels))} classes.")
        return adj, features.tocsr(), labels
        # return adj, features, labels

    def load_dblp(self):
        import scipy.sparse as sp
        from torch_geometric.io import read_npz
        """
        Load PyG-official dblp.npz from a given path,
        return (adj, features, labels) in the same format as _load_npz
        """
        npz_path = osp.join(self.root, "dblp", "dblp.npz")
        # PyG official loader
        data = read_npz(npz_path, to_undirected=True)

        # ===== adjacency =====
        adj = sp.csr_matrix(
            (np.ones(data.edge_index.shape[1]),
             (data.edge_index[0].numpy(), data.edge_index[1].numpy())),
            shape=(data.num_nodes, data.num_nodes)
        )

        # ===== features =====
        if data.x is not None:
            features = sp.csr_matrix(data.x.numpy(), dtype=np.float32)
        else:
            features = sp.eye(data.num_nodes, dtype=np.float32)

        # ===== labels =====
        labels = data.y.numpy()

        print(
            f"{self.name} loaded: {features.shape[0]} nodes, "
            f"{features.shape[1]} features, {len(np.unique(labels))} classes."
        )

        return adj, features, labels

    def load_wikics(self):
        raw_file = osp.join(self.root, "wikics", "raw", "data.json")
        if not osp.exists(raw_file):
            raise FileNotFoundError(
                f"{raw_file} not exist, please download wikics from PyG, for example: \n"
                f"from torch_geometric.datasets import WikiCS; WikiCS(root='{self.root}/wikics')"
            )

        print(f"Loading WikiCS from {raw_file} ...")
        with open(raw_file, "r") as f:
            data = json.load(f)


        features = np.array(data["features"], dtype=np.float32)
        labels = np.array(data["labels"], dtype=np.int64)


        src_list, dst_list = [], []
        for i, nbrs in enumerate(data["links"]):
            for j in nbrs:
                src_list.append(i)
                dst_list.append(j)
        edges = np.vstack([src_list, dst_list])  # [2, E]

        num_nodes = features.shape[0]
        adj = sp.csr_matrix((np.ones(edges.shape[1]), edges), shape=(num_nodes, num_nodes))
        adj = adj + adj.T
        adj[adj > 1] = 1
        adj.setdiag(0)
        adj = adj.tocsr()

        print(f"WikiCS loaded: {num_nodes} nodes, {features.shape[1]} features, {len(np.unique(labels))} classes.")
        return adj, sp.csr_matrix(features), labels

    def load_coauthor_cs(self):
        raw_file = osp.join(self.root, "coauthor_cs", "CS", "raw", "ms_academic_cs.npz")
        if not osp.exists(raw_file):
            raise FileNotFoundError(
                f"{raw_file} not exist, please load datasets from PyG：\n"
                f"from torch_geometric.datasets import Coauthor; Coauthor(root='{self.root}/coauthor_cs', name='CS')"
            )

        print(f"Loading Coauthor CS from {raw_file} ...")
        with np.load(raw_file) as loader:
            adj = sp.csr_matrix((loader['adj_data'], loader['adj_indices'], loader['adj_indptr']),
                                shape=loader['adj_shape'])
            features = sp.csr_matrix((loader['attr_data'], loader['attr_indices'], loader['attr_indptr']),
                                     shape=loader['attr_shape'])
            labels = loader['labels']

        adj = adj + adj.T
        adj[adj > 1] = 1
        adj.setdiag(0)
        adj = adj.tocsr()
        features = sp.csr_matrix(features, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)

        print(
            f"Coauthor CS loaded: {features.shape[0]} nodes, {features.shape[1]} features, {len(np.unique(labels))} classes.")
        return adj, features, labels

    def download_pubmed(self, name):
        base_url = "https://github.com/kimiyoung/planetoid/raw/master/data/"
        url = base_url + f"ind.pubmed.{name}"
        save_path = osp.join(self.root, f"ind.pubmed.{name}")
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, save_path)
        print(f"Saved to {save_path}")

    def parse_index_file(self, filename):
        index = []
        for line in open(filename):
            index.append(int(line.strip()))
        return index

    def largest_connected_components(self, adj, n_components=1):
        _, component_indices = sp.csgraph.connected_components(adj)
        component_sizes = np.bincount(component_indices)
        components_to_keep = np.argsort(component_sizes)[::-1][:n_components]
        nodes_to_keep = [i for i, c in enumerate(component_indices) if c in components_to_keep]
        print(f"Selecting {n_components} largest connected components")
        return nodes_to_keep


    def train_val_test_split(self):
        np.random.seed(self.seed)
        idx_train, idx_val, idx_test = [], [], []
        classes = np.unique(self.labels)
        for c in classes:
            c_idx = np.where(self.labels == c)[0]
            np.random.shuffle(c_idx)
            n_val = int(len(c_idx) * self.val_size)
            n_test = int(len(c_idx) * self.test_size)
            n_train = len(c_idx) - n_val - n_test
            idx_train.extend(c_idx[:n_train])
            idx_val.extend(c_idx[n_train:n_train + n_val])
            idx_test.extend(c_idx[n_train + n_val:])
        return np.array(idx_train), np.array(idx_val), np.array(idx_test)



    def add_label_noise(self, mapping=None):

        assert args.sim_threshold <= 0.6, \
            f"sim_threshold must be <= 0.6, but got {args.sim_threshold}"
        if args.noise_type == "asym":
            if args.dataset_name == "cora":
                mapping = {
                    0: 6,  # Case_Based -> Theory
                    1: 5,  # Genetic_Algorithms -> Rule_Learning
                    2: 3,  # Neural_Networks -> Probabilistic_Methods
                    3: 2,  # Probabilistic_Methods -> Neural_Networks
                    4: 0,  # Reinforcement_Learning -> Case_Based
                    5: 1,  # Rule_Learning -> Genetic_Algorithms
                    6: 4  # Theory -> Reinforcement_Learning
                }
            elif args.dataset_name == "citeseer":
                mapping = {
                    0: 1,  # Agents -> AI
                    1: 4,  # AI -> ML
                    2: 3,  # DB -> IR
                    3: 2,  # IR -> DB
                    4: 1,  # ML -> AI
                    5: 4  # HCI -> ML
                }
            elif args.dataset_name == "pubmed":
                mapping = {
                    0: 1,  # 0 → 1
                    1: 2,  # 1 → 2
                    2: 0  # 2 → 0
                }
            elif args.dataset_name == "coauthor_cs":
                mapping = {
                    0: 1, 1: 2, 2: 3, 3: 4, 4: 6,
                    5: 11, 6: 10, 7: 12, 8: 9, 9: 12,
                    10: 7, 11: 5, 12: 13, 13: 14, 14: 0
                }
            elif args.dataset_name == "wikics":
                mapping = {
                    0: 1,  # AI → ML
                    1: 6,  # ML → Data Mining
                    2: 3,  # DB → IR
                    3: 5,  # IR → NLP
                    4: 0,  # CV → AI
                    5: 4,  # NLP → CV
                    6: 2,  # DM → DB
                    7: 8,  # Networks → Security
                    8: 7,  # Security → Networks
                    9: 0,  # SE → AI
                }

        np.random.seed(self.seed)
        n_noisy = int(len(self.idx_train) * self.noise_ratio)
        noisy_idx = np.random.choice(self.idx_train, n_noisy, replace=False)
        classes = np.unique(self.labels)

        if args.noise_type == 'sym':

            for i in noisy_idx:
                old_label = self.labels[i]
                new_label = np.random.choice([c for c in classes if c != old_label])
                self.labels[i] = new_label
            print(f"Added symmetric noise to {n_noisy} training labels (ratio={self.noise_ratio})")

        elif args.noise_type == 'asym':

            if mapping is None:

                mapping = {classes[i]: classes[(i + 1) % len(classes)] for i in range(len(classes))}

            for i in noisy_idx:
                old_label = self.labels[i]
                if old_label in mapping:
                    self.labels[i] = mapping[old_label]
                else:

                    self.labels[i] = old_label

            print(f"Added asymmetric (pair-flip) noise to {n_noisy} training labels (ratio={self.noise_ratio})")

        elif args.noise_type == 'idn':

            from torch.nn import functional as F
            from gnn_noise.utils import adjust_data
            model = build_model4idn_noise(self.features, self.labels)
            model.eval()
            with torch.no_grad():
                features, edge_index, edge_weight = adjust_data(self.features, self.adj)
                logits, _ = model.forward(features, edge_index, edge_weight)
                probs = torch.exp(logits).cpu().numpy()


            true_probs = probs[np.arange(len(self.labels)), self.labels]
            confusion = 1 - true_probs


            np.random.seed(self.seed)
            n_noisy = int(len(self.idx_train) * self.noise_ratio)
            sorted_idx = np.argsort(-confusion[self.idx_train]) 
            noisy_idx = sorted_idx[:n_noisy]


            new_labels = self.labels.copy()
            top2 = np.argsort(-probs, axis=1)[:, 1]
            for i in self.idx_train[noisy_idx]:
                new_labels[i] = top2[i]

            self.labels = new_labels
            print(f"Added instance-dependent noise to {n_noisy} training labels (ratio={self.noise_ratio})")

        else:
            raise ValueError("noise_type must be either 'sym' or 'asym'")

        return noisy_idx

 
    def to_torch(self):
        import torch
        features = torch.FloatTensor(self.features.todense())
        adj = self.sparse_to_tensor(self.adj)
        labels = torch.LongTensor(self.labels)
        idx_train = torch.LongTensor(self.idx_train)
        idx_val = torch.LongTensor(self.idx_val)
        idx_test = torch.LongTensor(self.idx_test)
        return features, adj, labels, idx_train, idx_val, idx_test

    def sparse_to_tensor(self, sparse_mx):
        import torch
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse_coo_tensor(indices, values, shape)

    def __repr__(self):
        return f"{self.name}(nodes={self.features.shape[0]}, features={self.features.shape[1]}, classes={len(np.unique(self.labels))})"



def save_graph_npz(filename, features, edge_index, edge_weight):

    np.savez(
        filename,
        features=features.cpu().numpy(),
        edge_index=edge_index.cpu().numpy(),
        edge_weight=edge_weight.cpu().numpy()
    )


def load_graph_npz(filename, device='cpu'):

    data = np.load(filename)
    features = torch.tensor(data['features'], device=device, dtype=torch.float32)
    edge_index = torch.tensor(data['edge_index'], device=device, dtype=torch.long)
    edge_weight = torch.tensor(data['edge_weight'], device=device, dtype=torch.float32)
    return features, edge_index, edge_weight


def build_model4idn_noise(features, labels):

    from model.gcn4original_graph import GCN_Model


    model = GCN_Model(
        nfeat=features.shape[1],
        nhid=args.hidden,
        nclass=labels.max() + 1,
        dropout=args.dropout,
        device="cpu"
    )


    weight_path = "./weight/" + args.dataset_name + "-original.pth"
    if weight_path is not None:
        state_dict = torch.load(weight_path, map_location=args.device)
        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded pretrained model weights from: {weight_path}")
    else:
        print("Warning: weight_path not provided or file not found, using randomly initialized model.")

    return model

