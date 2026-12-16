# Testing File for Singular Pose

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
)
from model.model import SimplePoseNet
import matplotlib.pyplot as plt
from configparser import ConfigParser

config = ConfigParser()
config.read('config.ini')

COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # Head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # Arms
    (5, 11), (6, 12), (11, 12),              # Torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
]

COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

IMG_H = config.getint('CONFIG', 'img_h')
IMG_W = config.getint('CONFIG', 'img_w')
NUM_KEYPOINTS = config.getint('CONFIG', 'num_keypoints')

LIMB_COLOR = (0, 255, 128)
KP_COLOR = (0, 128, 255)
BOX_COLOR = (255, 180, 0)

# Estimator Model
class PoseEstimator:
    def __init__(self, weights_path, device, det_thresh=0.6, kp_thresh=0.3):
        self.device = device
        self.det_thresh = det_thresh
        self.kp_thresh = kp_thresh

        # Load person detector (COCO class 1 = person)
        det_weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        self.detector = fasterrcnn_mobilenet_v3_large_320_fpn(weights=det_weights).to(device)
        self.detector.eval()

        # Load trained pose model
        self.pose_model = SimplePoseNet(num_keypoints=NUM_KEYPOINTS, default_weights=False).to(device)
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        self.pose_model.load_state_dict(state_dict)
        self.pose_model.eval()

        self.to_tensor = T.ToTensor()
        self.pose_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def process_frame(self, frame_bgr):
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        det_input = self.to_tensor(img_rgb).to(self.device)

        # 1. Detect people
        det_out = self.detector([det_input])[0]
        keep = (det_out["labels"] == 1) & (det_out["scores"] >= self.det_thresh)
        boxes = det_out["boxes"][keep].cpu().numpy()

        # 2. Estimate pose for each detected person
        annotated = frame_bgr.copy()
        for box in boxes:
            crop, meta = crop_person(img_rgb, box)
            pose_input = self.pose_transform(crop).unsqueeze(0).to(self.device)
            heatmaps = self.pose_model(pose_input)
            keypoints = decode_heatmaps(heatmaps, meta)
            draw_pose(annotated, box, keypoints, kp_thresh=self.kp_thresh)

        return annotated

def crop_person(img_rgb, bbox_xyxy):
    # Crops detected person to 256x192
    img_h_orig, img_w_orig = img_rgb.shape[:2]
    bx1, by1, bx2, by2 = bbox_xyxy
    w, h = bx2 - bx1, by2 - by1
    cx, cy = bx1 + w / 2.0, by1 + h / 2.0

    w *= 1.25
    h *= 1.25

    aspect_ratio = IMG_W / IMG_H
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

    canvas = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)
    src_x1, src_y1 = max(0, x1), max(0, y1)
    src_x2, src_y2 = min(img_w_orig, x2), min(img_h_orig, y2)

    dst_x1, dst_y1 = src_x1 - x1, src_y1 - y1
    dst_x2, dst_y2 = dst_x1 + (src_x2 - src_x1), dst_y1 + (src_y2 - src_y1)

    if src_x2 > src_x1 and src_y2 > src_y1:
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = img_rgb[src_y1:src_y2, src_x1:src_x2]

    resized = cv2.resize(canvas, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
    meta = (x1, y1, crop_w, crop_h)
    return resized, meta


def decode_heatmaps(heatmaps, meta):
    # Convert heatmaps into keypoints based on peaks
    x1, y1, crop_w, crop_h = meta
    hm = heatmaps[0]
    k, h, w = hm.shape

    reshaped = hm.reshape(k, -1)
    max_vals, max_idx = torch.max(reshaped, dim=1)

    hm_x = (max_idx % w).float().cpu().numpy()
    hm_y = (max_idx // w).float().cpu().numpy()
    confs = max_vals.cpu().numpy()

    orig_x = x1 + hm_x * (crop_w / w)
    orig_y = y1 + hm_y * (crop_h / h)
    return np.stack([orig_x, orig_y, confs], axis=1)

@torch.no_grad()
def extract_primary_keypoints(estimator, frame_bgr):
    # Detects the highest-confidence person and returns keypoints
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    det_input = estimator.to_tensor(img_rgb).to(estimator.device)

    det_out = estimator.detector([det_input])[0]
    keep = (det_out["labels"] == 1) & (det_out["scores"] >= estimator.det_thresh)
    boxes = det_out["boxes"][keep]
    scores = det_out["scores"][keep]

    if len(boxes) == 0:
        raise RuntimeError("No person detected in one of the views.")

    # Pick the highest-confidence person detection
    best_idx = torch.argmax(scores).item()
    best_box = boxes[best_idx].cpu().numpy()

    crop, meta = crop_person(img_rgb, best_box)
    pose_input = estimator.pose_transform(crop).unsqueeze(0).to(estimator.device)
    heatmaps = estimator.pose_model(pose_input)
    return decode_heatmaps(heatmaps, meta)  # (17, 3)

def draw_pose(frame_bgr, bbox, keypoints, kp_thresh=0.3):
    # Draw skeleton connections
    for i, j in COCO_SKELETON:
        if keypoints[i, 2] >= kp_thresh and keypoints[j, 2] >= kp_thresh:
            pt1 = (int(keypoints[i, 0]), int(keypoints[i, 1]))
            pt2 = (int(keypoints[j, 0]), int(keypoints[j, 1]))
            cv2.line(frame_bgr, pt1, pt2, LIMB_COLOR, 2, cv2.LINE_AA)

    # Draw keypoint joints
    for x, y, conf in keypoints:
        if conf >= kp_thresh:
            cv2.circle(frame_bgr, (int(x), int(y)), 4, KP_COLOR, -1, cv2.LINE_AA)


def build_projection_matrix(K, R, t):
    # Computes 3x4 projection matrix P = K @ [R | t].
    Rt = np.concatenate([R, t], axis=1)
    return K @ Rt


def load_camera_params(calib_path):
    # Load Camera Params from file
    if calib_path:
        data = np.load(calib_path)
        P1 = build_projection_matrix(data["K1"], data["R1"], data["t1"])
        P2 = build_projection_matrix(data["K2"], data["R2"], data["t2"])
        return P1, P2

    else:
        raise FileNotFoundError("No valid calibration file found. Perform stereo calibration and try again")


def triangulate_pose(kps1, kps2, P1, P2, kp_thresh=0.3):
    # Triangulates keypoint locations and returns them + keypoint mask
    pts1 = kps1[:, :2].T.astype(np.float64)  # (2, 17)
    pts2 = kps2[:, :2].T.astype(np.float64)  # (2, 17)

    # Direct Linear Transform (DLT) triangulation -> (4, 17) homogeneous coords
    points_4d = cv2.triangulatePoints(P1, P2, pts1, pts2)
    points_3d = (points_4d[:3] / points_4d[3]).T  # (17, 3)

    valid_mask = (kps1[:, 2] >= kp_thresh) & (kps2[:, 2] >= kp_thresh)
    return points_3d, valid_mask


def visualize_3d_pose(points_3d, valid_mask):
    # Visualizes 3D pose in plt figure
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    xs = points_3d[:, 0]
    ys = points_3d[:, 2]
    zs = -points_3d[:, 1]

    ax.scatter(xs[valid_mask], ys[valid_mask], zs[valid_mask], c="red", s=40)

    for i, j in COCO_SKELETON:
        if valid_mask[i] and valid_mask[j]:
            ax.plot([xs[i], xs[j]], [ys[i], ys[j]], [zs[i], zs[j]], c="dodgerblue", linewidth=2)

    valid_pts = np.stack([xs[valid_mask], ys[valid_mask], zs[valid_mask]], axis=1)
    if len(valid_pts) > 0:
        center = valid_pts.mean(axis=0)
        max_range = np.ptp(valid_pts, axis=0).max() / 2.0 + 0.1
        ax.set_xlim(center[0] - max_range, center[0] + max_range)
        ax.set_ylim(center[1] - max_range, center[1] + max_range)
        ax.set_zlim(center[2] - max_range, center[2] + max_range)

    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Depth Z (meters)")
    ax.set_zlabel("Height -Y (meters)")
    ax.set_title("Triangulated 3D Pose")
    plt.show()


def main():
    img1 = "pose1.jpg"
    img2 = "pose2.jpg"
    calib = "stereo_calib.npz"

    img1 = cv2.imread(img1)
    img2 = cv2.imread(img2)
    if img1 is None or img2 is None:
        raise FileNotFoundError("Could not read one or both input images.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    estimator = PoseEstimator(weights_path="best_pose_model.pth", device=device, kp_thresh=0.3)

    print("Running 2D pose estimation on both views...")
    kps1 = extract_primary_keypoints(estimator, img1)
    kps2 = extract_primary_keypoints(estimator, img2)

    P1, P2 = load_camera_params(calib)
    points_3d, valid_mask = triangulate_pose(kps1, kps2, P1, P2, kp_thresh=0.3)

    visualize_3d_pose(points_3d, valid_mask)


if __name__ == "__main__":
    main()