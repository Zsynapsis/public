import os
import shutil

# 原始路径
src_dir = "vis_results"
# 目标路径
dst_dir = "json_vis_results"
os.makedirs(dst_dir, exist_ok=True)

img_list = [ 
    "05-15_00073_P0030943.jpg", 
    "06-05_00164_P0037991.jpg", 
    "06-05_00216_P0038051.jpg", 
]

for img_name in img_list:
    src_path = os.path.join(src_dir, img_name)
    dst_path = os.path.join(dst_dir, img_name)
    if os.path.exists(src_path):
        shutil.move(src_path, dst_path)
        print(f"Moved {img_name} to {dst_dir}")
    else:
        print(f"File not found: {src_path}")
