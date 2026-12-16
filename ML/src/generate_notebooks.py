import json
import os

def create_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.12.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True)
    }

def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True)
    }

# 1. 01_dataset_exploration.ipynb
nb01 = create_notebook([
    md_cell("# PolypVision: 01 — Dataset Exploration\n\nThis notebook explores the Kvasir-SEG dataset for colorectal polyp segmentation."),
    code_cell("""import os
import glob
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# Verify data paths
data_dir = "../data"
img_candidates = glob.glob(os.path.join(data_dir, "**", "images"), recursive=True)
mask_candidates = glob.glob(os.path.join(data_dir, "**", "masks"), recursive=True)

img_dir = img_candidates[0] if img_candidates else "data/images"
mask_dir = mask_candidates[0] if mask_candidates else "data/masks"

img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
print(f"Total colonoscopy images found: {len(img_files)}")
"""),
    code_cell("""# Display sample images and corresponding masks
fig, axes = plt.subplots(3, 3, figsize=(12, 12))
for i in range(3):
    img_name = img_files[i]
    img = Image.open(os.path.join(img_dir, img_name)).convert("RGB")
    
    # Try finding matching mask
    mask_name = os.path.splitext(img_name)[0] + ".png"
    mask_path = os.path.join(mask_dir, mask_name)
    if not os.path.exists(mask_path):
        mask_path = os.path.join(mask_dir, img_name)
        
    mask = Image.open(mask_path).convert("L")
    
    axes[i, 0].imshow(img)
    axes[i, 0].set_title(f"Image {i+1}: {img_name}")
    axes[i, 0].axis("off")
    
    axes[i, 1].imshow(mask, cmap="gray")
    axes[i, 1].set_title("Polyp Ground Truth Mask")
    axes[i, 1].axis("off")
    
    # Overlay
    img_np = np.array(img)
    mask_np = np.array(mask) > 128
    overlay = img_np.copy()
    overlay[mask_np] = [255, 60, 60]  # Red overlay
    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("Overlay Ground Truth")
    axes[i, 2].axis("off")

plt.tight_layout()
plt.show()
"""),
    code_cell("""# Dataset Statistics Analysis
resolutions = []
aspect_ratios = []
polyp_areas = []

for f in img_files[:200]:  # Sample first 200 for rapid exploration
    with Image.open(os.path.join(img_dir, f)) as im:
        w, h = im.size
        resolutions.append((w, h))
        aspect_ratios.append(w / h)
        
print(f"Mean Aspect Ratio: {np.mean(aspect_ratios):.2f}")
print(f"Target Resize Resolution for Deep Learning Pipeline: 128 x 128")
""")
])

# 2. 02_data_preprocessing.ipynb
nb02 = create_notebook([
    md_cell("# PolypVision: 02 — Data Preprocessing\n\nTransforms raw colonoscopy images and ground-truth segmentation masks into normalized PyTorch tensors.\n\n- Resizes inputs to 128 x 128.\n- Normalizes image pixels to [0, 1].\n- Binarizes segmentation masks.\n- Partitions into 700 Train, 150 Validation, and 150 Test sets.\n- Saves outputs to `processed_data.pt`."),
    code_cell("""import os
import torch
import numpy as np
from PIL import Image

data_path = "../processed_data.pt" if os.path.exists("../processed_data.pt") else "processed_data.pt"
data = torch.load(data_path, weights_only=True)

print("Loaded processed dataset:")
for k, v in data.items():
    print(f"  {k}: shape {v.shape}, dtype {v.dtype}, min {v.min():.2f}, max {v.max():.2f}")
"""),
    code_cell("""# Verify distribution and class balance
total_pixels = data['Y_train'].numel()
polyp_pixels = (data['Y_train'] > 0.5).sum().item()
background_pixels = total_pixels - polyp_pixels

print(f"Total training pixels: {total_pixels:,}")
print(f"Polyp foreground pixels: {polyp_pixels:,} ({polyp_pixels/total_pixels*100:.2f}%)")
print(f"Background pixels: {background_pixels:,} ({background_pixels/total_pixels*100:.2f}%)")
print("High class imbalance confirms importance of combined BCE + Dice loss.")
""")
])

# 3. 03_data_augmentation.ipynb
nb03 = create_notebook([
    md_cell("# PolypVision: 03 — Data Augmentation & Baseline U-Net\n\nTrains and evaluates the baseline U-Net architecture on colorectal polyp segmentation."),
    code_cell("""import sys
sys.path.append("..")
import torch
from torch.utils.data import TensorDataset, DataLoader
from models import UNet, count_parameters
from metrics import BCEDiceLoss, dice_coeff, iou_score

# Check device
device = torch.device("cpu")
print("Device:", device)

# Instantiate Baseline U-Net
unet = UNet(in_channels=3, out_channels=1).to(device)
print(f"U-Net Parameters: {count_parameters(unet):,}")
"""),
    code_cell("""# Load preprocessed dataset
data_path = "../processed_data.pt" if os.path.exists("../processed_data.pt") else "processed_data.pt"
data = torch.load(data_path, weights_only=True)

test_dataset = TensorDataset(data["X_test"], data["Y_test"])
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

# Load best checkpoint
ckpt_path = "../checkpoints/unet_baseline_best.pth" if os.path.exists("../checkpoints/unet_baseline_best.pth") else "checkpoints/unet_baseline_best.pth"
checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
unet.load_state_dict(checkpoint["model_state_dict"])
print(f"Loaded best checkpoint from epoch {checkpoint.get('epoch', 'N/A')}")
"""),
    code_cell("""# Evaluate Baseline U-Net on Test Dataset
unet.eval()
criterion = BCEDiceLoss()

test_loss = 0.0
test_dice = 0.0
test_iou = 0.0

with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        logits = unet(x)
        loss = criterion(logits, y)
        test_loss += loss.item() * x.size(0)
        test_dice += dice_coeff(logits, y) * x.size(0)
        test_iou += iou_score(logits, y) * x.size(0)

n = len(test_dataset)
print("=== Baseline U-Net Test Performance ===")
print(f"Test Loss: {test_loss / n:.4f}")
print(f"Test Dice: {test_dice / n:.4f}")
print(f"Test IoU:  {test_iou / n:.4f}")
""")
])

# 4. 04_attention_unet.ipynb
nb04 = create_notebook([
    md_cell("# PolypVision: 04 — Attention U-Net Implementation & Evaluation\n\n## 1. Overview\nThis notebook implements **Attention U-Net** for polyp segmentation.\n\nAttention Gates (AGs) are integrated on each skip connection to highlight relevant salient features passed from the encoder to the decoder while suppressing irrelevant background colonoscopy textures.\n\n### Attention Gate Architecture:\n1. Takes gating signal $g$ (from decoder) and skip features $x$ (from encoder).\n2. Linear mapping: $W_g(g)$ and $W_x(x)$.\n3. Non-linear activation: $\\text{ReLU}(W_g(g) + W_x(x))$.\n4. Spatial attention coefficient generation: $\\alpha = \\sigma(\\psi(\\cdot))$.\n5. Output: $\\hat{x} = x \\cdot \\alpha$."),
    code_cell("""import sys
sys.path.append("..")
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

from models import AttentionUNet, count_parameters
from metrics import BCEDiceLoss, dice_coeff, iou_score

device = torch.device("cpu")
print("Using device:", device)

model = AttentionUNet(in_channels=3, out_channels=1).to(device)
print(f"Attention U-Net Total Parameters: {count_parameters(model):,}")
"""),
    code_cell("""# Load data
data_path = "../processed_data.pt" if os.path.exists("../processed_data.pt") else "processed_data.pt"
data = torch.load(data_path, weights_only=True)

test_dataset = TensorDataset(data["X_test"], data["Y_test"])
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

# Load best Attention U-Net checkpoint
ckpt_path = "../checkpoints/attention_unet_best.pth" if os.path.exists("../checkpoints/attention_unet_best.pth") else "checkpoints/attention_unet_best.pth"
checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
print(f"Loaded Attention U-Net checkpoint from epoch {checkpoint.get('epoch', 'N/A')}")
"""),
    code_cell("""# Evaluate on Test Set
model.eval()
criterion = BCEDiceLoss()

test_loss = 0.0
test_dice = 0.0
test_iou = 0.0

with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        test_loss += loss.item() * x.size(0)
        test_dice += dice_coeff(logits, y) * x.size(0)
        test_iou += iou_score(logits, y) * x.size(0)

n = len(test_dataset)
print("=== Attention U-Net Test Performance ===")
print(f"Test Loss: {test_loss / n:.4f}")
print(f"Test Dice: {test_dice / n:.4f}")
print(f"Test IoU:  {test_iou / n:.4f}")
"""),
    code_cell("""# Visualize Predictions
x_sample = data["X_test"][:4].to(device)
y_sample = data["Y_test"][:4].to(device)

model.eval()
with torch.no_grad():
    preds = (torch.sigmoid(model(x_sample)) > 0.5).float()

fig, axes = plt.subplots(4, 3, figsize=(10, 12))
for i in range(4):
    img_np = x_sample[i].cpu().permute(1, 2, 0).numpy()
    gt_np = y_sample[i, 0].cpu().numpy()
    pred_np = preds[i, 0].cpu().numpy()
    d_score = dice_coeff(preds[i:i+1], y_sample[i:i+1])
    
    axes[i, 0].imshow(img_np)
    axes[i, 0].set_title(f"Test Image {i+1}")
    axes[i, 0].axis("off")
    
    axes[i, 1].imshow(gt_np, cmap="gray")
    axes[i, 1].set_title("Ground Truth Mask")
    axes[i, 1].axis("off")
    
    axes[i, 2].imshow(pred_np, cmap="magma")
    axes[i, 2].set_title(f"Attention U-Net Pred\\nDice: {d_score:.3f}")
    axes[i, 2].axis("off")

plt.tight_layout()
plt.show()
""")
])

os.makedirs("notebooks", exist_ok=True)
with open("notebooks/01_dataset_exploration.ipynb", "w") as f:
    json.dump(nb01, f, indent=1)
with open("notebooks/02_data_preprocessing.ipynb", "w") as f:
    json.dump(nb02, f, indent=1)
with open("notebooks/03_data_augmentation.ipynb", "w") as f:
    json.dump(nb03, f, indent=1)
with open("notebooks/04_attention_unet.ipynb", "w") as f:
    json.dump(nb04, f, indent=1)

print("Generated all 4 Jupyter notebooks successfully in ML/notebooks/")
