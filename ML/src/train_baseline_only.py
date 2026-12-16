import os
import time
import torch
from torch.utils.data import TensorDataset, DataLoader

from ML.src.models import UNet, count_parameters
from ML.src.metrics import BCEDiceLoss, dice_coeff, iou_score

def set_seed(seed=42):
    torch.manual_seed(seed)

def main():
    set_seed(42)
    device = "cpu"
    data = torch.load("ML/processed_data.pt", weights_only=True)
    
    train_dataset = TensorDataset(data["X_train"], data["Y_train"])
    val_dataset = TensorDataset(data["X_val"], data["Y_val"])
    test_dataset = TensorDataset(data["X_test"], data["Y_test"])
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)
    
    model = UNet(in_channels=3, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = BCEDiceLoss()
    
    os.makedirs("ML/checkpoints", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    
    best_val_dice = -1.0
    
    print("Training Standard U-Net to produce unet_baseline_best.pth ...")
    for epoch in range(1, 11):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            
        model.eval()
        val_dice_total = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x)
                val_dice_total += dice_coeff(logits, y) * x.size(0)
        val_dice = val_dice_total / len(val_dataset)
        
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_dice": val_dice
            }
            torch.save(state, "ML/checkpoints/unet_baseline_best.pth")
            torch.save(state, "checkpoints/unet_baseline_best.pth")
            print(f"Epoch {epoch:02d}: Val Dice {val_dice:.4f} [BEST SAVED]")
        else:
            print(f"Epoch {epoch:02d}: Val Dice {val_dice:.4f}")
            
    print("Successfully saved ML/checkpoints/unet_baseline_best.pth and checkpoints/unet_baseline_best.pth")

if __name__ == "__main__":
    main()
