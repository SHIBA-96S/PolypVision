import os
import json
import time
import torch
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np

from ML.src.models import UNet, AttentionUNet, count_parameters
from ML.src.metrics import BCEDiceLoss, dice_coeff, iou_score

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

def load_data():
    path = "ML/processed_data.pt" if os.path.exists("ML/processed_data.pt") else "processed_data.pt"
    data = torch.load(path, weights_only=True)
    return data

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * x.size(0)
        total_dice += dice_coeff(logits, y) * x.size(0)
        total_iou += iou_score(logits, y) * x.size(0)
        
    n = len(dataloader.dataset)
    return total_loss / n, total_dice / n, total_iou / n

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            
            total_loss += loss.item() * x.size(0)
            total_dice += dice_coeff(logits, y) * x.size(0)
            total_iou += iou_score(logits, y) * x.size(0)
            
    n = len(dataloader.dataset)
    return total_loss / n, total_dice / n, total_iou / n

def measure_inference_time(model, sample_tensor, device, runs=50):
    model.eval()
    sample = sample_tensor[:1].to(device)
    # Warmup
    for _ in range(10):
        with torch.no_grad():
            _ = model(sample)
            
    start = time.perf_counter()
    for _ in range(runs):
        with torch.no_grad():
            _ = model(sample)
    end = time.perf_counter()
    return ((end - start) / runs) * 1000.0  # ms per image

def train_model(model_name, model, train_loader, val_loader, test_loader, epochs=10, lr=0.001, device="cpu"):
    print(f"\n==========================================")
    print(f" Training {model_name} on {device}")
    print(f"==========================================")
    
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = BCEDiceLoss()
    
    history = {
        "train_loss": [], "val_loss": [],
        "train_dice": [], "val_dice": [],
        "train_iou": [], "val_iou": []
    }
    
    best_val_dice = -1.0
    checkpoint_dir = "ML/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    
    filename = "unet_baseline_best.pth" if "Baseline" in model_name else "attention_unet_best.pth"
    best_ckpt_path = os.path.join(checkpoint_dir, filename)
    root_ckpt_path = os.path.join("checkpoints", filename)
    
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_dice, tr_iou = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_dice, val_iou = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0
        
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_dice"].append(tr_dice)
        history["val_dice"].append(val_dice)
        history["train_iou"].append(tr_iou)
        history["val_iou"].append(val_iou)
        
        saved = ""
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": val_dice,
                "val_iou": val_iou,
                "val_loss": val_loss
            }
            torch.save(state, best_ckpt_path)
            torch.save(state, root_ckpt_path)
            saved = " [BEST MODEL SAVED]"
            
        print(f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] - Train Loss: {tr_loss:.4f}, Dice: {tr_dice:.4f}, IoU: {tr_iou:.4f} | Val Loss: {val_loss:.4f}, Dice: {val_dice:.4f}, IoU: {val_iou:.4f}{saved}")

    # Load best checkpoint for test set evaluation
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    
    test_loss, test_dice, test_iou = evaluate(model, test_loader, criterion, device)
    
    # Measure latency
    sample = next(iter(test_loader))[0]
    inf_time = measure_inference_time(model, sample, device)
    
    print(f"\n--- {model_name} Final Test Evaluation ---")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Dice: {test_dice:.4f}")
    print(f"  Test IoU:  {test_iou:.4f}")
    print(f"  Inference Time: {inf_time:.2f} ms/image")
    print(f"  Parameters: {count_parameters(model):,}")
    
    return {
        "model_name": model_name,
        "test_loss": float(test_loss),
        "test_dice": float(test_dice),
        "test_iou": float(test_iou),
        "params": int(count_parameters(model)),
        "inference_time_ms": float(inf_time),
        "history": history
    }

def main():
    set_seed(42)
    device = "cpu"
    print(f"Using device: {device}")
    
    data = load_data()
    train_dataset = TensorDataset(data["X_train"], data["Y_train"])
    val_dataset = TensorDataset(data["X_val"], data["Y_val"])
    test_dataset = TensorDataset(data["X_test"], data["Y_test"])
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)
    
    # 1. Train Standard U-Net Baseline
    unet = UNet(in_channels=3, out_channels=1)
    unet_results = train_model("Standard U-Net", unet, train_loader, val_loader, test_loader, epochs=10, lr=0.001, device=device)
    
    # 2. Train Attention U-Net
    set_seed(42)
    att_unet = AttentionUNet(in_channels=3, out_channels=1)
    att_results = train_model("Attention U-Net", att_unet, train_loader, val_loader, test_loader, epochs=10, lr=0.001, device=device)
    
    # Save comparison metrics
    results = {
        "unet": unet_results,
        "attention_unet": att_results
    }
    with open("ML/evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
        
    # Generate Training Curves Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    epochs = range(1, 11)
    
    # Loss
    axes[0].plot(epochs, unet_results["history"]["val_loss"], "b--", label="U-Net Val Loss")
    axes[0].plot(epochs, att_results["history"]["val_loss"], "r-", label="Att U-Net Val Loss")
    axes[0].set_title("Validation Loss Comparison")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (BCE + Dice)")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()
    
    # Dice
    axes[1].plot(epochs, unet_results["history"]["val_dice"], "b--", label="U-Net Val Dice")
    axes[1].plot(epochs, att_results["history"]["val_dice"], "r-", label="Att U-Net Val Dice")
    axes[1].set_title("Validation Dice Score Comparison")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()
    
    # IoU
    axes[2].plot(epochs, unet_results["history"]["val_iou"], "b--", label="U-Net Val IoU")
    axes[2].plot(epochs, att_results["history"]["val_iou"], "r-", label="Att U-Net Val IoU")
    axes[2].set_title("Validation IoU Comparison")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("IoU Score")
    axes[2].grid(True, linestyle=":", alpha=0.6)
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig("ML/comparison_curves.png", dpi=200)
    plt.close()
    
    # Visual segmentation predictions comparison
    X_test = data["X_test"][:4]
    Y_test = data["Y_test"][:4]
    
    unet.eval()
    att_unet.eval()
    with torch.no_grad():
        unet_preds = (torch.sigmoid(unet(X_test)) > 0.5).float()
        att_preds = (torch.sigmoid(att_unet(X_test)) > 0.5).float()
        
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for i in range(4):
        # Image
        img_np = X_test[i].permute(1, 2, 0).numpy()
        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(f"Test Sample {i+1}\nColonoscopy Image")
        axes[i, 0].axis("off")
        
        # Ground Truth
        gt_np = Y_test[i, 0].numpy()
        axes[i, 1].imshow(gt_np, cmap="gray")
        axes[i, 1].set_title("Ground Truth Mask")
        axes[i, 1].axis("off")
        
        # U-Net Pred
        u_np = unet_preds[i, 0].numpy()
        axes[i, 2].imshow(u_np, cmap="copper")
        axes[i, 2].set_title(f"Standard U-Net\nDice: {dice_coeff(unet_preds[i:i+1], Y_test[i:i+1]):.3f}")
        axes[i, 2].axis("off")
        
        # Attention U-Net Pred
        att_np = att_preds[i, 0].numpy()
        axes[i, 3].imshow(att_np, cmap="magma")
        axes[i, 3].set_title(f"Attention U-Net\nDice: {dice_coeff(att_preds[i:i+1], Y_test[i:i+1]):.3f}")
        axes[i, 3].axis("off")
        
    plt.tight_layout()
    plt.savefig("ML/test_predictions.png", dpi=200)
    plt.close()
    print("\nVisualizations saved to ML/comparison_curves.png and ML/test_predictions.png")

if __name__ == "__main__":
    main()
