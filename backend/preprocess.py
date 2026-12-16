import io
from PIL import Image
import numpy as np
import torch
import torchvision.transforms as T

TARGET_SIZE = (128, 128)

def preprocess_image(image_bytes: bytes):
    """
    Validates and preprocesses an uploaded colonoscopy image.
    Returns:
        tensor: torch.FloatTensor of shape (1, 3, 128, 128) normalized to [0, 1]
        orig_img: PIL Image in RGB format
    """
    try:
        orig_img = Image.open(io.BytesIO(image_bytes))
        orig_img = orig_img.convert("RGB")
    except Exception as e:
        raise ValueError(f"Invalid image file format: {str(e)}")

    # Resize to model input size (128, 128)
    resized_img = orig_img.resize(TARGET_SIZE, Image.BILINEAR)
    
    # Normalize to [0, 1] float tensor
    img_arr = np.array(resized_img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(img_arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, 128, 128)
    
    return tensor, orig_img, resized_img
