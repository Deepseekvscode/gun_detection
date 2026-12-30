import time
import random
import csv
from pathlib import Path

import torch
import torchvision
import yaml

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor, resize
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Gun_Detection_15K"
OUTPUT = ROOT / "results/SSDLite_Gun_Experiment_03"
CLASSES = ["gun"]
EPOCHS = 30
BATCH_SIZE = 4
IMAGE_SIZE = 320
DEVICE = torch.device("cuda:0")

random.seed(42)
torch.manual_seed(42)

config = yaml.safe_load((DATA / "data.yaml").read_text())
assert config["names"] == CLASSES
assert torch.cuda.is_available()
OUTPUT.mkdir(parents=True, exist_ok=True)

class GunDataset(Dataset):
    def __init__(self, split):
        self.images = sorted(p for p in (DATA / split / "images").iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"])
        self.labels = DATA / split / "labels"
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        path = self.images[idx]
        image = Image.open(path).convert("RGB")
        image = resize(to_tensor(image), [IMAGE_SIZE, IMAGE_SIZE])
        boxes, labels = [], []
        annotation = self.labels / (path.stem + ".txt")
        if annotation.exists():
            for line in annotation.read_text().splitlines():
                cls, x, y, w, h = map(float, line.split())
                x1 = max(0, (x - w / 2) * IMAGE_SIZE)
                y1 = max(0, (y - h / 2) * IMAGE_SIZE)
                x2 = min(IMAGE_SIZE, (x + w / 2) * IMAGE_SIZE)
                y2 = min(IMAGE_SIZE, (y + h / 2) * IMAGE_SIZE)
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(int(cls) + 1)
        return image, {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "labels": torch.tensor(labels, dtype=torch.int64)}

def collate_fn(batch):
    return tuple(zip(*batch))

train_dataset = GunDataset("train")
print(f"Training images: {len(train_dataset)}")
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, collate_fn=collate_fn, pin_memory=True)

pretrained = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT)
model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=len(CLASSES) + 1)
state = model.state_dict()
compatible = {k: v for k, v in pretrained.state_dict().items() if k in state and state[k].shape == v.shape and not k.startswith("head.classification_head")}
model.load_state_dict(compatible, strict=False)
del pretrained
print("Transferred tensors:", len(compatible))

model.to(DEVICE)
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0001)
print("GPU:", torch.cuda.get_device_name(0))
print("Parameters:", sum(p.numel() for p in model.parameters()))

torch.cuda.reset_peak_memory_stats()
start = time.time()

with open(OUTPUT / "results.csv", "w") as file:
    writer = csv.writer(file)
    writer.writerow(["epoch", "train_loss", "seconds"])
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        epoch_start = time.time()
        for images, targets in train_loader:
            images = [im.to(DEVICE) for im in images]
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        torch.cuda.synchronize()
        average_loss = total_loss / len(train_loader)
        duration = time.time() - epoch_start
        print(f"Epoch {epoch + 1}/{EPOCHS} | Loss: {average_loss:.4f} | Time: {duration:.2f}s", flush=True)
        writer.writerow([epoch + 1, average_loss, duration])
        file.flush()
        torch.save(model.state_dict(), OUTPUT / f"epoch_{epoch + 1:02d}.pth")

torch.save(model.state_dict(), OUTPUT / "last.pth")
print("\nTraining completed.")
print("Total time:", round(time.time() - start, 2), "seconds")
print("Peak allocated GPU memory:", round(torch.cuda.max_memory_allocated() / 1024**3, 3), "GiB")
print("Results:", OUTPUT)
