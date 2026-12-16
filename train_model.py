import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from configparser import ConfigParser

from dataset.COCOPoseDataset import COCOPoseDataset
from model.model import SimplePoseNet, JointsMSELoss
from model.train import train_one_epoch
from model.evaluate import evaluate

config = ConfigParser()
config.read('config.ini')

DATA_DIR = config['CONFIG']["data_dir"]
BATCH_SIZE = config.getint('CONFIG', 'batch_size')
NUM_WORKERS = config.getint('CONFIG', 'num_workers')
NUM_KEYPOINTS = config.getint('CONFIG', 'num_keypoints')
LR = config.getfloat('CONFIG', 'lr')
EPOCHS = config.getint('CONFIG', 'epochs')
SAVE_PATH = config['CONFIG']["save_path"]

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = COCOPoseDataset(
        img_dir=os.path.join(DATA_DIR, "train2017"),
        ann_file=os.path.join(DATA_DIR, "annotations/person_keypoints_train2017.json"),
        is_train=True,
    )
    val_dataset = COCOPoseDataset(
        img_dir=os.path.join(DATA_DIR, "val2017"),
        ann_file=os.path.join(DATA_DIR, "annotations/person_keypoints_val2017.json"),
        is_train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = SimplePoseNet(num_keypoints=NUM_KEYPOINTS).to(device)
    criterion = JointsMSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[12, 17], gamma=0.1)

    best_pck = 0.0

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_pck = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"Epoch [{epoch}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Val PCK@0.05: {val_pck:.2f}%"
        )

        if val_pck > best_pck:
            best_pck = val_pck
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  -> Saved new best model ({best_pck:.2f}% PCK)")