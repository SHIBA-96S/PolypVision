import os
import torch
import numpy as np
from PIL import Image

def export_samples():
    data_path = "ML/processed_data.pt" if os.path.exists("ML/processed_data.pt") else "processed_data.pt"
    data = torch.load(data_path, weights_only=True)
    
    os.makedirs("backend/samples", exist_ok=True)
    os.makedirs("frontend/public/samples", exist_ok=True)
    
    X_test = data["X_test"]
    Y_test = data["Y_test"]
    
    for i in range(min(5, len(X_test))):
        img_np = (X_test[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        mask_np = (Y_test[i, 0].numpy() * 255).astype(np.uint8)
        
        img_pil = Image.fromarray(img_np)
        mask_pil = Image.fromarray(mask_np)
        
        img_pil.save(f"backend/samples/test_sample_{i+1}.jpg")
        mask_pil.save(f"backend/samples/test_sample_{i+1}_mask.png")
        
        img_pil.save(f"frontend/public/samples/test_sample_{i+1}.jpg")
        mask_pil.save(f"frontend/public/samples/test_sample_{i+1}_mask.png")
        
    print("Saved 5 test samples to backend/samples/ and frontend/public/samples/")

if __name__ == "__main__":
    export_samples()
