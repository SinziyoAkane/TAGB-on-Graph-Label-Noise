#!/bin/bash
# 设置 PYTHONPATH 为 GNN_noise_label 根目录
export PYTHONPATH=$(pwd)/..

# ----------------- 配置 -----------------
DATASETS=("cora" "citeseer")
NOISE_TYPES=("sym" "asym" "idn")
NOISE_RATIOS=(0.4 0.3 0.2)
REPEATS=3

# ----------------- 执行 -----------------
for repeat in $(seq 1 $REPEATS)
do
    for dataset in "${DATASETS[@]}"
    do
        for noise_type in "${NOISE_TYPES[@]}"
        do
            for noise_ratio in "${NOISE_RATIOS[@]}"
            do
                echo "------------------------------------------"
                echo "Running: repeat=$repeat, dataset=$dataset, noise_type=$noise_type, noise_ratio=$noise_ratio"
                echo "------------------------------------------"

                python train4trainer.py \
                    --dataset_name $dataset \
                    --noise_type $noise_type \
                    --noise_ratio $noise_ratio
            done
        done
    done
done

for repeat in $(seq 1 $REPEATS)
do
    for dataset in "${DATASETS[@]}"
    do
        for noise_type in "${NOISE_TYPES[@]}"
        do
            for noise_ratio in "${NOISE_RATIOS[@]}"
            do
                echo "------------------------------------------"
                echo "Running: repeat=$repeat, dataset=$dataset, noise_type=$noise_type, noise_ratio=$noise_ratio"
                echo "------------------------------------------"

                python train4trainer.py \
                    --dataset_name $dataset \
                    --noise_type $noise_type \
                    --noise_ratio $noise_ratio \
                    --threshold 0.8
            done
        done
    done
done

#DATASETS=("pubmed")
#NOISE_TYPES=("sym" "asym" "idn")
#NOISE_RATIOS=(0.2 0.3 0.4)
#REPEATS=5
#
## ----------------- 执行 -----------------
#for repeat in $(seq 1 $REPEATS)
#do
#    for dataset in "${DATASETS[@]}"
#    do
#        for noise_type in "${NOISE_TYPES[@]}"
#        do
#            for noise_ratio in "${NOISE_RATIOS[@]}"
#            do
#                echo "------------------------------------------"
#                echo "Running: repeat=$repeat, dataset=$dataset, noise_type=$noise_type, noise_ratio=$noise_ratio"
#                echo "------------------------------------------"
#
#                python train_on_original_graph.py \
#                    --dataset_name $dataset \
#                    --noise_type $noise_type \
#                    --noise_ratio $noise_ratio
#            done
#        done
#    done
#done