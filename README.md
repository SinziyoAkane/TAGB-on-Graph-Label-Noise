# TAGB-on-Graph-Label-Noise
This is source code from paper TAGB, against to label noise in Graph yield. For `TAGB-Granular_Ball_Communitie_Technical_Supplement.pdf`, this supplement provides detailed experimental settings, additional experimental results, complexity analysis, and theoretical proofs.

---

# Granular-Ball Communities for Robust Graph Learning under Label Noise

**TAGB consists of two sequential stages: graph topology–attribute enhancement and robust training.**

## Stage 1: Topology–Attribute Enhancement
In the first stage, TAGB applies the topology–attribute enhancement module to refine the original graph structure and node features based on granular ball representations.
This stage produces an enhanced graph that serves as the input for robust training.
Example command:
``` bash
python train.py \
  --dataset_name Cora \
  --min_synonyms 50 \
  --hidden 64 \
  --contrast_epochs 50 \
  --num_pos 5 \
  --num_neg 5 \
  --t_low 0.003 \
  --t_high 0.01 \
  --device cuda:0
```
The enhanced graph will be saved in file named data.
## Stage 2: Robust Training
In the second stage, TAGB performs robust graph learning on the enhanced graph, leveraging granular ball consistency and noise-aware supervision to mitigate label noise.
Example command:
``` bash
python train4trainer.py \
  --dataset_name Cora \
  --noise_type sym \
  --noise_rate 0.4 \
  --min_synonyms 50 \
  --epochs 200 \
  --warm_epochs 50 \
  --threshold 0.8 \
  --hops 2 \
  --alpha 0.4 \
  --device cuda:0
```
The log file will save in file named log.

---

# Supported Datasets
TAGB supports five commonly used benchmark graph datasets:
- [Cora](https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz)
- [CiteSeer](https://linqs-data.soe.ucsc.edu/public/lbc/citeseer.tgz)
- [PubMed](https://linqs-data.soe.ucsc.edu/public/Pubmed-Diabetes.tgz)
- [Coauthor-CS](https://github.com/shchur/gnn-benchmark/raw/master/data/npz/ms_academic%20cs.npz)
- [DBLP](https://github.com/abojchevski/graph2gauss)

All datasets can be automatically downloaded and processed by the provided scripts.
