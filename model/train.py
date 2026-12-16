from tqdm import tqdm

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for imgs, heatmaps, weights, _ in tqdm(loader, desc="Training", leave=False):
        imgs = imgs.to(device)
        heatmaps = heatmaps.to(device)
        weights = weights.to(device)

        optimizer.zero_grad()
        preds = model(imgs)
        loss = criterion(preds, heatmaps, weights)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

    return running_loss / len(loader.dataset)