import os
import cv2
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from pycocotools.coco import COCO
from configparser import ConfigParser

config = ConfigParser()
config.read('config.ini')

IMG_H = config.getint('CONFIG', 'img_h')
IMG_W = config.getint('CONFIG', 'img_w')
HM_H = config.getint('CONFIG', 'hm_h')
HM_W = config.getint('CONFIG', 'hm_w')
NUM_KEYPOINTS = config.getint('CONFIG', 'num_keypoints')
SIGMA = config.getfloat('CONFIG', 'sigma')

# COCO left/right keypoint index pairs to swap during horizontal flip
COCO_FLIP_PAIRS = [
    (1, 2),   # eyes
    (3, 4),   # ears
    (5, 6),   # shoulders
    (7, 8),   # elbows
    (9, 10),  # wrists
    (11, 12), # hips
    (13, 14), # knees
    (15, 16), # ankles
]

class COCOPoseDataset(Dataset):
    def __init__(self, img_dir, ann_file, is_train=True):
        self.img_dir = img_dir
        self.is_train = is_train
        self.coco = COCO(ann_file)

        self.img_h = IMG_H
        self.img_w = IMG_W
        self.hm_h = HM_H
        self.hm_w = HM_W
        self.num_keypoints = NUM_KEYPOINTS
        self.sigma = SIGMA

        # Filter for valid person annotations 
        self.samples = []
        cat_ids = self.coco.getCatIds(catNms=["person"])
        ann_ids = self.coco.getAnnIds(catIds=cat_ids, iscrowd=False)
        for ann in self.coco.loadAnns(ann_ids):
            if ann["num_keypoints"] > 0 and ann["bbox"][2] > 1 and ann["bbox"][3] > 1:
                img_info = self.coco.loadImgs(ann["image_id"])[0]
                self.samples.append({
                    "file_name": img_info["file_name"],
                    "bbox": ann["bbox"],
                    "keypoints": np.array(ann["keypoints"], dtype=np.float32).reshape(-1, 3),
                })

        self.samples = self.samples[:32]
        self.normalize = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.samples)

    def _crop_and_resize(self, img, bbox, keypoints):
        # Crops person with 25% padding and resizes to 192x256
        img_h_orig, img_w_orig = img.shape[:2]
        x, y, w, h = bbox

        cx, cy = x + w / 2.0, y + h / 2.0
        w *= 1.25
        h *= 1.25

        aspect_ratio = self.img_w / self.img_h
        if w > aspect_ratio * h:
            h = w / aspect_ratio
        else:
            w = h * aspect_ratio

        x1 = int(round(cx - w / 2.0))
        y1 = int(round(cy - h / 2.0))
        x2 = int(round(cx + w / 2.0))
        y2 = int(round(cy + h / 2.0))

        crop_w = max(1, x2 - x1)
        crop_h = max(1, y2 - y1)

        # Pad with zeros if crop extends outside image
        canvas = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)
        src_x1, src_y1 = max(0, x1), max(0, y1)
        src_x2, src_y2 = min(img_w_orig, x2), min(img_h_orig, y2)

        dst_x1, dst_y1 = src_x1 - x1, src_y1 - y1
        dst_x2, dst_y2 = dst_x1 + (src_x2 - src_x1), dst_y1 + (src_y2 - src_y1)

        if src_x2 > src_x1 and src_y2 > src_y1:
            canvas[dst_y1:dst_y2, dst_x1:dst_x2] = img[src_y1:src_y2, src_x1:src_x2]

        resized_img = cv2.resize(canvas, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)

        # Transform keypoints to resized crop coords
        kps = keypoints.copy()
        kps[:, 0] = (kps[:, 0] - x1) * (self.img_w / crop_w)
        kps[:, 1] = (kps[:, 1] - y1) * (self.img_h / crop_h)
        return resized_img, kps

    def _generate_heatmaps(self, keypoints):
        # Generates Gaussian heatmaps and visibility weights
        heatmaps = np.zeros((self.num_keypoints, self.hm_h, self.hm_w), dtype=np.float32)
        weights = np.zeros((self.num_keypoints, 1, 1), dtype=np.float32)
        gt_coords = np.zeros((self.num_keypoints, 2), dtype=np.float32)

        stride_x = self.img_w / self.hm_w
        stride_y = self.img_h / self.hm_h

        yy, xx = np.meshgrid(np.arange(self.hm_h), np.arange(self.hm_w), indexing="ij")

        for i in range(self.num_keypoints):
            x, y, v = keypoints[i]
            if v > 0 and 0 <= x < self.img_w and 0 <= y < self.img_h:
                hm_x = x / stride_x
                hm_y = y / stride_y
                gt_coords[i] = [hm_x, hm_y]
                heatmaps[i] = np.exp(-((xx - hm_x) ** 2 + (yy - hm_y) ** 2) / (2 * self.sigma ** 2))
                weights[i] = 1.0

        return heatmaps, weights, gt_coords

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = os.path.join(self.img_dir, sample["file_name"])
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img, kps = self._crop_and_resize(img, sample["bbox"], sample["keypoints"])

        # Random Horizontal Flip with Left/Right Keypoint Swapping
        if self.is_train and random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1, :])
            kps[:, 0] = self.img_w - 1 - kps[:, 0]
            for left, right in COCO_FLIP_PAIRS:
                kps[[left, right]] = kps[[right, left]]

        heatmaps, weights, gt_coords = self._generate_heatmaps(kps)
        img_tensor = self.normalize(img)

        return (
            img_tensor,
            torch.from_numpy(heatmaps),
            torch.from_numpy(weights),
            torch.from_numpy(gt_coords),
        )


