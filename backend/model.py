
import sys
import time
import io
import base64
from pathlib import Path
from functools import lru_cache

import torch
import numpy as np
from PIL import Image

# Set project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_SRC_DIR = PROJECT_ROOT / "ML" / "src"
CHECKPOINT_DIR = PROJECT_ROOT / "ML" / "checkpoints"

# Add ML source folder to Python's import path
if str(ML_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(ML_SRC_DIR))

# Import model architectures
from models import UNet, AttentionUNet, count_parameters

DEVICE = torch.device("cpu")


# Get the checkpoint path
def get_checkpoint_path(model_type):
    filenames = {
        "unet": "unet_baseline_best.pth",
        "attention_unet": "attention_unet_best.pth"
    }

    if model_type not in filenames:
        raise ValueError(f"Invalid model type: {model_type}")

    checkpoint_path = CHECKPOINT_DIR / filenames[model_type]

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    return str(checkpoint_path)


# Check model availability
def is_model_available(model_type):
    try:
        get_checkpoint_path(model_type)
        return True
    except (ValueError, FileNotFoundError):
        return False


# Load and cache the model
@lru_cache(maxsize=2)
def load_model(model_type):
    if model_type == "unet":
        model = UNet()
    elif model_type == "attention_unet":
        model = AttentionUNet()
    else:
        raise ValueError(f"Invalid model type: {model_type}")

    checkpoint_path = get_checkpoint_path(model_type)

    # Load trained weights
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# Convert an image array to Base64
def tensor_to_base64_png(image_array):
    image = Image.fromarray(image_array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return f"data:image/png;base64,{encoded}"


# Run segmentation on the preprocessed image
def run_inference(image_tensor, orig_pil, model_type="attention_unet"):

    model = load_model(model_type)

    # Generate the segmentation prediction
    start_time = time.perf_counter()

    with torch.no_grad():
        logits = model(image_tensor.to(DEVICE))
        probabilities = torch.sigmoid(logits)
        mask = (
            probabilities > 0.5
        ).squeeze().cpu().numpy().astype(np.uint8)

    inference_time = (
        time.perf_counter() - start_time
    ) * 1000

    # Resize the mask to original image dimensions
    original_width, original_height = orig_pil.size

    mask_image = Image.fromarray(mask * 255)
    mask_image = mask_image.resize(
        (original_width, original_height),
        Image.Resampling.NEAREST
    )

    mask_array = np.asarray(mask_image) > 128

    # Create the binary mask visualization
    mask_visual = np.zeros(
        (original_height, original_width, 3),
        dtype=np.uint8
    )

    mask_visual[mask_array] = [255, 255, 255]

    mask_base64 = tensor_to_base64_png(mask_visual)

    # Create a red overlay on the original image
    original_array = np.asarray(
        orig_pil.convert("RGB")
    ).copy()

    overlay_array = original_array.copy()

    alpha = 0.55
    overlay_color = np.array(
        [239, 68, 68],
        dtype=np.float32
    )

    overlay_array[mask_array] = (
        alpha * overlay_color
        + (1 - alpha) * overlay_array[mask_array]
    ).astype(np.uint8)

    # Add a yellow boundary around the predicted region
    try:
        import cv2

        contours, _ = cv2.findContours(
            mask_array.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            overlay_array,
            contours,
            -1,
            (255, 255, 0),
            2
        )
    except ImportError:
        pass

    overlay_base64 = tensor_to_base64_png(overlay_array)

    # Calculate segmentation statistics
    polyp_pixel_count = int(np.sum(mask_array))

    total_pixels = original_width * original_height

    polyp_area_percentage = (
        polyp_pixel_count / total_pixels
    ) * 100

    polyp_detected = polyp_pixel_count > 20

    # Return results in the format expected by main.py
    return {
        "model_type": model_type,
        "inference_time_ms": round(inference_time, 2),
        "input_size": [original_width, original_height],
        "mask_base64": mask_base64,
        "overlay_base64": overlay_base64,
        "polyp_detected": polyp_detected,
        "polyp_pixel_count": polyp_pixel_count,
        "polyp_area_percentage": round(
            polyp_area_percentage, 2
        )
    }
