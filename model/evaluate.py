import torch
from tqdm import tqdm
from configparser import ConfigParser

config = ConfigParser()
config.read('config.ini')

HM_H = config.getint('CONFIG', 'hm_h')
HM_W = config.getint('CONFIG', 'hm_w')

def get_max_preds(heatmaps):
    # Decodes (x, y) coordinates from predicted heatmaps.
    batch_size, num_joints, _, w = heatmaps.shape
    reshaped = heatmaps.reshape(batch_size, num_joints, -1)
    max_indices = torch.argmax(reshaped, dim=2)

    x = (max_indices % w).float()
    y = (max_indices // w).float()
    return torch.stack([x, y], dim=2)


def compute_pck(pred_heatmaps, gt_coords, target_weights, threshold=0.05):
    # Computes Percentage of Correct Keypoints from visible keypoints
    preds = get_max_preds(pred_heatmaps)
    dists = torch.norm(preds - gt_coords, dim=2)  # (B, K)

    max_dist = threshold * max(HM_H, HM_W)
    visible = target_weights.squeeze(-1).squeeze(-1) > 0  # (B, K)

    correct = (dists <= max_dist) & visible
    total_visible = visible.sum().item()

    return correct.sum().item(), total_visible

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    total_correct = 0
    total_visible = 0

    for imgs, heatmaps, weights, gt_coords in tqdm(loader, desc="Evaluating", leave=False):
        imgs = imgs.to(device)
        heatmaps = heatmaps.to(device)
        weights = weights.to(device)
        gt_coords = gt_coords.to(device)

        preds = model(imgs)
        loss = criterion(preds, heatmaps, weights)
        running_loss += loss.item() * imgs.size(0)

        correct, visible = compute_pck(
            preds, gt_coords, weights, threshold=0.05
        )
        total_correct += correct
        total_visible += visible

    avg_loss = running_loss / len(loader.dataset)
    pck = (total_correct / total_visible) * 100.0 if total_visible > 0 else 0.0
    return avg_loss, pck
