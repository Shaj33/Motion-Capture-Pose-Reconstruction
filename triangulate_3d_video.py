import cv2
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

from triangulate_pose import (
    PoseEstimator,
    COCO_SKELETON,
    extract_primary_keypoints,
    load_camera_params,
    triangulate_pose,
)


def render_3d_frame(fig, ax, points_3d, valid_mask, axis_limits):
    # Render Singular 3D Frame of Video
    ax.cla()

    # OpenCV (X right, Y down, Z forward) -> Matplotlib (X right, Y forward, Z up)
    xs = points_3d[:, 0]
    ys = points_3d[:, 2]
    zs = -points_3d[:, 1]

    ax.scatter(xs[valid_mask], ys[valid_mask], zs[valid_mask], c="red", s=35)
    for i, j in COCO_SKELETON:
        if valid_mask[i] and valid_mask[j]:
            ax.plot([xs[i], xs[j]], [ys[i], ys[j]], [zs[i], zs[j]], c="dodgerblue", linewidth=2)

    (x_min, x_max), (y_min, y_max), (z_min, z_max) = axis_limits
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Depth Z (m)")
    ax.set_zlabel("Height -Y (m)")
    ax.set_title("3D Pose Sequence")

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def compute_global_limits(all_points, all_masks):
    # Compute Spatial Boundaries for video
    valid_pts = []
    for pts, mask in zip(all_points, all_masks):
        if mask.any():
            xs, ys, zs = pts[mask, 0], pts[mask, 2], -pts[mask, 1]
            valid_pts.append(np.stack([xs, ys, zs], axis=1))

    if not valid_pts:
        return (-1, 1), (0, 2), (-1, 1)

    stacked = np.concatenate(valid_pts, axis=0)
    center = stacked.mean(axis=0)
    half_range = np.ptp(stacked, axis=0).max() / 2.0 + 0.15
    return (
        (center[0] - half_range, center[0] + half_range),
        (center[1] - half_range, center[1] + half_range),
        (center[2] - half_range, center[2] + half_range),
    )


if __name__ == "__main__":
    weights = "best_pose_model.pth"
    vid1 = "vid1.mp4"
    vid2 = "vid2.mp4" 
    calib = "stereo_calib.npz" # Stereo Calibration file
    out = "3d_video.mp4" # Video Output title
    thr = 0.3 # Threshold for Keypoint confidence
    frameSkip = 1 # Process every Nth frame
    offset = 0 # Frame offset between videos. + skips frames in vid 2, - skips frames in vid 1
    smooth = 0.3 # EMA Temporal Smoothing Value

    cap1 = cv2.VideoCapture(vid1)
    cap2 = cv2.VideoCapture(vid2)
    if not cap1.isOpened() or not cap2.isOpened():
        raise FileNotFoundError("Could not open one or both video files.")

    # Apply optional frame offset to align video start times
    if offset > 0:
        cap2.set(cv2.CAP_PROP_POS_FRAMES, offset)
    elif offset < 0:
        cap1.set(cv2.CAP_PROP_POS_FRAMES, abs(offset))

    fps = cap1.get(cv2.CAP_PROP_FPS) or 30.0
    out_fps = fps / frameSkip
    total_frames = int(min(
        cap1.get(cv2.CAP_PROP_FRAME_COUNT) - max(0, -offset),
        cap2.get(cv2.CAP_PROP_FRAME_COUNT) - max(0, offset),
    ))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    estimator = PoseEstimator(weights_path=weights, device=device, kp_thresh=thr)

    P1, P2 = load_camera_params(calib)
    all_points = []
    all_masks = []
    prev_points = None

    print(f"Processing {total_frames // frameSkip} frames on {device}...")
    frame_idx = 0
    pbar = tqdm(total=max(1, total_frames // frameSkip), desc="Triangulating")

    while True:
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        if not ret1 or not ret2:
            break

        if frame_idx % frameSkip != 0:
            frame_idx += 1
            continue

        try:
            kps1 = extract_primary_keypoints(estimator, frame1)
            kps2 = extract_primary_keypoints(estimator, frame2)
            pts_3d, valid_mask = triangulate_pose(kps1, kps2, P1, P2, kp_thresh=thr)

            # Temporal EMA smoothing to reduce 3D jitter
            if prev_points is not None:
                pts_3d = np.where(
                    valid_mask[:, None],
                    smooth * pts_3d + (1.0 - smooth) * prev_points,
                    prev_points,
                )
            prev_points = pts_3d.copy()
        except RuntimeError:
            # No person detected in one of the frames, so go back to previous frame
            pts_3d = prev_points.copy() if prev_points is not None else np.zeros((17, 3))
            valid_mask = np.zeros(17, dtype=bool)

        all_points.append(pts_3d)
        all_masks.append(valid_mask)
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap1.release()
    cap2.release()

    # 3D Video Render
    print(f"Rendering 3D video to {out}...")
    axis_limits = compute_global_limits(all_points, all_masks)
    fig = plt.figure(figsize=(6, 6), dpi=100)
    ax = fig.add_subplot(111, projection="3d")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out, fourcc, out_fps, (600, 600))

    for pts, mask in tqdm(zip(all_points, all_masks), total=len(all_points), desc="Rendering"):
        bgr_frame = render_3d_frame(fig, ax, pts, mask, axis_limits)
        writer.write(bgr_frame)

    writer.release()
    plt.close(fig)
    print("Done.")
