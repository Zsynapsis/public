#!/usr/bin/env bash

CONFIG=$1
GPUS=$2
PORT=${PORT:-29301}

#PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
/data/zzz/miniconda3/envs/vit-comer/bin/python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/train.py $CONFIG --launcher pytorch --deterministic ${@:3}

# sh dist_train.sh configs/ade20k/upernet_vit_comer_tiny_512_160k_ade20k.py 4 --seed 2023