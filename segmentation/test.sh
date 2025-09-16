kill -9 $(lsof -t /dev/nvidia*)
sleep 1s

# tiny
sh dist_test.sh configs/ade20k/upernet_vit_comer_tiny_512_160k_ade20k.py /path/to/checkpoint_file 8 --eval mIoU


# recommended environment: torch1.9 + cuda11.1
pip install mmcv-full==1.4.2 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 torchaudio==0.9.0 -f https://download.pytorch.org/whl/torch_stable.html
pip install timm==0.4.12
pip install mmdet==2.22.0 # for Mask2Former
pip install mmsegmentation==0.20.2
ln -s ../detection/ops ./
cd ops & sh make.sh # compile deformable attention