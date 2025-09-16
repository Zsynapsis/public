'''
SeqFormer Inference with optional metrics and visualization
'''
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pycocotools.mask as mask_util

import util.misc as utils
from models import build_model

CLASSES = ["crop", "weed"]

transform = T.Compose([
    T.Resize(360),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def get_args_parser():
    parser = argparse.ArgumentParser('SeqFormer Inference', add_help=False)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_backbone', default=1e-5, type=float)
    parser.add_argument('--batch_size', default=2, type=int)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=150, type=int)
    parser.add_argument('--lr_drop', default=100, type=int)
    parser.add_argument('--clip_max_norm', default=0.1, type=float)
    parser.add_argument('--with_box_refine', default=True, action='store_true')
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--backbone', default='resnet50', type=str)
    parser.add_argument('--dilation', action='store_true')
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'))
    parser.add_argument('--position_embedding_scale', default=2 * np.pi, type=float)
    parser.add_argument('--num_feature_levels', default=4, type=int)
    parser.add_argument('--enc_layers', default=6, type=int)
    parser.add_argument('--dec_layers', default=6, type=int)
    parser.add_argument('--dim_feedforward', default=1024, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--dropout', default=0.1, type=float)
    parser.add_argument('--nheads', default=8, type=int)
    parser.add_argument('--num_queries', default=300, type=int)
    parser.add_argument('--dec_n_points', default=4, type=int)
    parser.add_argument('--enc_n_points', default=4, type=int)
    parser.add_argument('--rel_coord', default=True, action='store_true')
    parser.add_argument('--masks', action='store_true')
    parser.add_argument('--mask_out_stride', default=4, type=int)
    parser.add_argument('--no_aux_loss', dest='aux_loss', action='store_false')
    parser.add_argument('--set_cost_class', default=1, type=float)
    parser.add_argument('--set_cost_bbox', default=5, type=float)
    parser.add_argument('--set_cost_giou', default=2, type=float)
    parser.add_argument('--mask_loss_coef', default=2, type=float)
    parser.add_argument('--dice_loss_coef', default=5, type=float)
    parser.add_argument('--cls_loss_coef', default=2, type=float)
    parser.add_argument('--bbox_loss_coef', default=5, type=float)
    parser.add_argument('--giou_loss_coef', default=2, type=float)
    parser.add_argument('--focal_alpha', default=0.25, type=float)
    parser.add_argument('--img_path', default='/data/zzz/SeqFormer/datasets/ytvis/val/')
    parser.add_argument('--ann_path', default='/data/zzz/SeqFormer/datasets/ytvis/annotations/instances_val_sub.json')
    parser.add_argument('--save_path', default='results.json')
    parser.add_argument('--dataset_file', default='YoutubeVIS')
    parser.add_argument('--coco_path', type=str)
    parser.add_argument('--coco_panoptic_path', type=str)
    parser.add_argument('--remove_difficult', action='store_true')
    parser.add_argument('--output_dir', default='output_ytvos')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=2, type=int)
    parser.add_argument('--resume', default='')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N')
    parser.add_argument('--eval', action='store_false')
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--num_frames', default=1, type=int)
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url', default='env://', type=str)
    parser.add_argument('--compute_metrics', action='store_true')
    parser.add_argument('--visualize', action='store_true')
    return parser

def print_metrics(all_ious, all_scores=None):
    if not all_ious:
        print("No IoU could be computed (maybe no predictions matched GT).")
        return
    mean_iou = np.mean(all_ious)
    median_iou = np.median(all_ious)
    iou_50 = np.mean([iou >= 0.5 for iou in all_ious])
    iou_75 = np.mean([iou >= 0.75 for iou in all_ious])
    print("=== Segmentation Metrics ===")
    print(f"Number of predicted instances compared: {len(all_ious)}")
    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Median IoU: {median_iou:.4f}")
    print(f"IoU >= 0.5: {iou_50*100:.2f}%")
    print(f"IoU >= 0.75: {iou_75*100:.2f}%")
    if all_scores is not None:
        print(f"Mean prediction score: {np.mean(all_scores):.4f}")

def compute_mask_iou(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return intersection / union

def main(args):
    device = torch.device(args.device)
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.makedirs("vis_results", exist_ok=True)

    # Load model
    model, criterion, postprocessors = build_model(args)
    model.to(device)
    state_dict = torch.load(args.model_path)['model']
    model.load_state_dict(state_dict)
    model.eval()

    # Load annotations for metrics
    if args.compute_metrics:
        annotations = json.load(open(args.ann_path, 'rb'))['annotations']
        gt_dict = defaultdict(lambda: defaultdict(list))
        for ann in annotations:
            vid_id = ann['video_id']
            for f_idx, seg in enumerate(ann['segmentations']):
                if seg is None:
                    continue
                gt_dict[vid_id][f_idx].append({'rle': seg, 'category_id': ann['category_id']})

    videos = json.load(open(args.ann_path, 'rb'))['videos']
    result = []
    all_ious = []

    for i, video in enumerate(videos):
        vid_id = video['id']
        vid_len = video['length']
        file_names = video['file_names']
        video_name_len = 10

        # Load images
        img_set = [transform(Image.open(Path(args.img_path)/f)).unsqueeze(0).to(device) for f in file_names]
        img = torch.cat(img_set, 0)
        model.detr.num_frames = vid_len

        outputs = model.inference(img, img.shape[-1], img.shape[-2])
        logits = outputs['pred_logits'][0]
        output_mask = outputs['pred_masks'][0]
        scores = logits.sigmoid().cpu().detach().numpy()

        # Top-10 queries
        hit_dict = {}
        topkv, indices10 = torch.topk(logits.sigmoid().cpu().detach().flatten(0), k=10)
        for idx in indices10.tolist():
            queryid = idx // (len(CLASSES)+1)
            hit_dict.setdefault(queryid, []).append(idx % (len(CLASSES)+1))

        im0 = Image.open(Path(args.img_path)/file_names[0])
        overlay = np.array(im0.convert("RGB"))
        colors = [np.array([255,0,0]), np.array([0,255,0]), np.array([0,0,255]),
                  np.array([255,255,0]), np.array([255,0,255]), np.array([0,255,255])]

        for idx, inst_id in enumerate(hit_dict.keys()):
            color = colors[idx % len(colors)]
            masks = output_mask[inst_id]
            pred_masks = F.interpolate(masks[:, None, :, :], (im0.size[1], im0.size[0]), mode="bilinear", align_corners=False)
            pred_masks = pred_masks.sigmoid().cpu().detach().numpy() > 0.5

            for class_id in hit_dict[inst_id]:
                score = scores[inst_id, class_id]
                if score < 0.4:
                    continue
                mask_vis = pred_masks[0,0].astype(np.uint8)
                if args.visualize:
                    overlay[mask_vis>0] = overlay[mask_vis>0]*0.5 + color*0.5

                instance = {'video_id': vid_id, 'video_name': file_names[0][:video_name_len],
                            'score': float(score), 'category_id': int(class_id)}
                segmentation = []
                for n in range(vid_len):
                    if score < 0.4:
                        segmentation.append(None)
                    else:
                        mask = pred_masks[n,0].astype(np.uint8)
                        # Compute metrics
                        if args.compute_metrics:
                            frame_gt = gt_dict[vid_id].get(n, [])
                            frame_ious = []
                            for gt_ann in frame_gt:
                                if gt_ann['category_id'] != class_id:
                                    continue
                                gt_mask = mask_util.decode(gt_ann['rle']).astype(np.uint8)
                                iou = compute_mask_iou(mask, gt_mask)
                                frame_ious.append(iou)
                            if frame_ious:
                                all_ious.append(np.mean(frame_ious))
                        rle = mask_util.encode(np.array(mask[:,:,None], order='F'))[0]
                        rle['counts'] = rle['counts'].decode('utf-8')
                        segmentation.append(rle)
                instance['segmentations'] = segmentation
                result.append(instance)

        # if args.visualize:
        #     plt.imshow(overlay)
        #     plt.title(f"Video {i} overlay")
        #     plt.axis("off")
        #     plt.savefig(f"./vis_results/vis_{i}.png")
        #     plt.close()
        if args.visualize:
            save_name = file_names[0]  # 直接用原图文件名
            save_path = os.path.join("vis_results", save_name)
            plt.imshow(overlay)
            plt.title(f"{save_name} overlay")
            plt.axis("off")
            plt.savefig(save_path)
            plt.close()
            print(f"Saved overlay: {save_path}")


    # Save results
    with open(args.save_path, 'w', encoding='utf-8') as f:
        json.dump(result, f)

    # Print metrics
    if args.compute_metrics:
        print_metrics(all_ious)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('SeqFormer Inference', parents=[get_args_parser()])
    args = parser.parse_args()

    main(args)