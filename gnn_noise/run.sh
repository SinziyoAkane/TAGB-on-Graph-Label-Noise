#!/bin/bash

export PYTHONPATH=$(pwd)/..


DATASETS=("cora" "citeseer")
NOISE_TYPES=("sym" "asym" "idn")
NOISE_RATIOS=(0.4 0.3 0.2)
REPEATS=3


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
                    --threshold 0.4
            done
        done
    done
done
