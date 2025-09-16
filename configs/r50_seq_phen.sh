#!/usr/bin/env bash
set -x

# 2031  ls $CONDA_PREFIX/lib/libcublas*.so*
# 2032  export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
# sh ./configs/r50_seq_phen.sh  2>&1 | tee -a ./outputs/train_$(date +%m%d_%H%M).log
# python3 inference.py  --masks --backbone resnet50 --model_path outputs/phenobench_finetune/checkpoint0019.pth --save_path results.json 

# 训练参数
DATA_PATH="./datasets/ytvis"        # 修改为你的 PhenoBench 数据集路径
OUTPUT_DIR="./outputs/phenobench_finetune"
PRETRAIN_WEIGHTS="./premodel/r50_weight.pth"  # 官方预训练权重
NUM_FRAMES=1
BATCH_SIZE=8
EPOCHS=20
LR=2e-5
NUM_WORKERS=8

# 使用 torch.distributed 多卡训练
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m torch.distributed.launch --nproc_per_node=4 --use_env \
    main.py \
    --dataset_file YoutubeVIS \
    --ytvis_path  $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --pretrain_weights $PRETRAIN_WEIGHTS \
    --backbone resnet50 \
    --num_frames $NUM_FRAMES \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr $LR \
    --lr_drop 15 \
    --num_workers $NUM_WORKERS \
    --with_box_refine \
    --masks \
    --rel_coord \
    --eval 
