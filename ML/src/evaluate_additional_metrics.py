
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

# Set project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "ML" / "processed_data.pt"
CHECKPOINT_DIR = PROJECT_ROOT / "ML" / "checkpoints"
RESULTS_PATH = PROJECT_ROOT / "ML" / "results" / "evaluation_results.json"

# Add project root to Python's import path
sys.path.insert(0, str(PROJECT_ROOT))

# Import model architectures
from ML.src.models import UNet, AttentionUNet

DEVICE = torch.device("cpu")


# Load a trained model checkpoint
def load_trained_model(model_type):
    if model_type == "unet":
        model = UNet(in_channels=3, out_channels=1)
        filename = "unet_baseline_best.pth"

    elif model_type == "attention_unet":
        model = AttentionUNet(in_channels=3, out_channels=1)
        filename = "attention_unet_best.pth"

    else:
        raise ValueError("Unknown model type")

    checkpoint_path = CHECKPOINT_DIR / filename

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model


# Calculate pixel-level evaluation metrics
def evaluate_metrics(model, test_loader):
    tp = 0
    tn = 0
    fp = 0
    fn = 0

    model.eval()

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            # Generate binary predictions
            logits = model(images)
            predictions = (torch.sigmoid(logits) >= 0.5)
            targets = (masks >= 0.5)

            # Count correctly and incorrectly classified pixels
            tp += int((predictions & targets).sum().item())
            tn += int((~predictions & ~targets).sum().item())
            fp += int((predictions & ~targets).sum().item())
            fn += int((~predictions & targets).sum().item())

    # Calculate the four metrics
    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total if total else 0.0

    precision = (
        tp / (tp + fp) if (tp + fp) else 0.0
    )

    recall = (
        tp / (tp + fn) if (tp + fn) else 0.0
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if (2 * tp + fp + fn) else 0.0
    )

    return {
        "test_accuracy": accuracy,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,

        # Short aliases for dashboard compatibility
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,

        "confusion_counts": {
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn
        }
    }


def main():
    print("Loading saved test dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    data = torch.load(
        DATA_PATH,
        map_location="cpu",
        weights_only=True
    )

    test_dataset = TensorDataset(
        data["X_test"],
        data["Y_test"]
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=4,
        shuffle=False
    )

    print(f"Test samples: {len(test_dataset)}")

    # Preserve existing Dice, IoU and training history
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH, "r") as file:
            results = json.load(file)
    else:
        raise FileNotFoundError(
            f"Existing evaluation results not found: {RESULTS_PATH}"
        )

    # Evaluate both trained models
    models = {
        "unet": "Standard U-Net",
        "attention_unet": "Attention U-Net"
    }

    for model_type, display_name in models.items():
        print(f"\nEvaluating {display_name}...")

        model = load_trained_model(model_type)
        metrics = evaluate_metrics(model, test_loader)

        # Add new metrics without removing existing results
        results[model_type].update(metrics)

        print(f"Accuracy:  {metrics['test_accuracy'] * 100:.2f}%")
        print(f"Precision: {metrics['test_precision'] * 100:.2f}%")
        print(f"Recall:    {metrics['test_recall'] * 100:.2f}%")
        print(f"F1 Score:  {metrics['test_f1'] * 100:.2f}%")

    # Save updated evaluation results
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_PATH, "w") as file:
        json.dump(results, file, indent=2)

    print("\nEvaluation completed successfully!")
    print(f"Updated results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
