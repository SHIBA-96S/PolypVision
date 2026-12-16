import os
import glob
import torch
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

def prepare_data():
    data_dir = "ML/data"
    # Find images and masks folder
    img_candidates = glob.glob(os.path.join(data_dir, "**", "images"), recursive=True)
    mask_candidates = glob.glob(os.path.join(data_dir, "**", "masks"), recursive=True)
    
    if not img_candidates or not mask_candidates:
        print("Images or masks directory not found!")
        return
        
    img_dir = img_candidates[0]
    mask_dir = mask_candidates[0]
    print(f"Loading images from {img_dir} and masks from {mask_dir}")
    
    # List all image files
    valid_exts = (".jpg", ".jpeg", ".png")
    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(valid_exts)])
    
    images = []
    masks = []
    
    target_size = (128, 128)
    
    for f in img_files:
        img_path = os.path.join(img_dir, f)
        mask_path = os.path.join(mask_dir, f)
        if not os.path.exists(mask_path):
            # Try png if jpg or vice versa
            base = os.path.splitext(f)[0]
            matches = glob.glob(os.path.join(mask_dir, base + ".*"))
            if matches:
                mask_path = matches[0]
            else:
                continue
                
        # Load and resize
        with Image.open(img_path) as img:
            img = img.convert("RGB").resize(target_size, Image.BILINEAR)
            img_arr = np.array(img, dtype=np.float32) / 255.0  # (128, 128, 3)
            img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1)  # (3, 128, 128)
            
        with Image.open(mask_path) as msk:
            msk = msk.convert("L").resize(target_size, Image.NEAREST)
            msk_arr = np.array(msk, dtype=np.float32) / 255.0
            msk_arr = (msk_arr > 0.5).astype(np.float32)  # Binary 0 or 1
            msk_tensor = torch.from_numpy(msk_arr).unsqueeze(0)  # (1, 128, 128)
            
        images.append(img_tensor)
        masks.append(msk_tensor)
        
    images = torch.stack(images)  # (N, 3, 128, 128)
    masks = torch.stack(masks)    # (N, 1, 128, 128)
    print(f"Total processed samples: {len(images)}")
    print(f"Images tensor shape: {images.shape}, Masks tensor shape: {masks.shape}")
    
    # Train: 700, Val: 150, Test: 150 (Total 1000)
    indices = np.arange(len(images))
    train_idx, temp_idx = train_test_split(indices, train_size=700, random_state=42, shuffle=True)
    val_idx, test_idx = train_test_split(temp_idx, train_size=150, test_size=150, random_state=42, shuffle=True)
    
    data_dict = {
        "X_train": images[train_idx],
        "Y_train": masks[train_idx],
        "X_val": images[val_idx],
        "Y_val": masks[val_idx],
        "X_test": images[test_idx],
        "Y_test": masks[test_idx]
    }
    
    print("\nDataset split summary:")
    for k, v in data_dict.items():
        print(f"  {k}: shape {v.shape}, dtype {v.dtype}, min {v.min().item():.2f}, max {v.max().item():.2f}")
        
    torch.save(data_dict, "ML/processed_data.pt")
    # Also save to root processed_data.pt for backward compatibility
    torch.save(data_dict, "processed_data.pt")
    print("\nSuccessfully saved to ML/processed_data.pt and processed_data.pt")

if __name__ == "__main__":
    prepare_data()
