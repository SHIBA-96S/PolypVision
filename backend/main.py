import json
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from schemas import HealthResponse, AboutResponse, PredictResponse
from preprocess import preprocess_image
from model import run_inference, is_model_available, get_checkpoint_path


app = FastAPI(
    title="PolypVision API",
    description="Efficient Colorectal Polyp Segmentation Using Attention-Based Deep Learning",
    version="1.1.0",
)

# Local Vite development origins. Add the deployed frontend origin when hosting.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER_TEXT = (
    "PolypVision is an academic research prototype designed for computer-aided polyp "
    "segmentation and benchmark evaluation. It does NOT provide clinical medical diagnoses "
    "and must not be used as a substitute for evaluation by qualified medical gastroenterologists."
)

# main.py is in <project-root>/backend, so parents[1] is the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_FILE = PROJECT_ROOT / "ML" / "results" / "evaluation_results.json"


def load_evaluation_results() -> Dict[str, Any]:
    """Read saved evaluation metrics and training history; never trains a model."""
    if not EVALUATION_FILE.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation file not found: {EVALUATION_FILE}",
        )

    try:
        with EVALUATION_FILE.open("r", encoding="utf-8") as file:
            results = json.load(file)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Evaluation JSON is invalid: {exc}",
        ) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not read evaluation results: {exc}",
        ) from exc

    if not isinstance(results, dict):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Evaluation JSON must contain a JSON object.",
        )
    return results


def build_model_result(raw_result: Any) -> Dict[str, Any]:
    """Return a predictable response shape for the React dashboard."""
    raw = raw_result if isinstance(raw_result, dict) else {}
    history = raw.get("history", {})
    history = history if isinstance(history, dict) else {}

    return {
        "test_loss": raw.get("test_loss"),
        "test_dice": raw.get("test_dice"),
        "test_iou": raw.get("test_iou"),
        "test_accuracy": raw.get("test_accuracy"),
        "test_precision": raw.get("test_precision"),
        "test_recall": raw.get("test_recall"),
        "test_f1": raw.get("test_f1"),
        "confusion_counts": raw.get("confusion_counts", {}),
        "params": raw.get("params", raw.get("parameters")),
        "inference_time_ms": raw.get("inference_time_ms"),
        "history": {
            "train_loss": history.get("train_loss", []),
            "val_loss": history.get("val_loss", []),
            "train_dice": history.get("train_dice", []),
            "val_dice": history.get("val_dice", []),
            "train_iou": history.get("train_iou", []),
            "val_iou": history.get("val_iou", []),
        },
    }


def get_all_model_results(results: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "Standard U-Net": build_model_result(results.get("unet")),
        "Attention U-Net": build_model_result(results.get("attention_unet")),
    }


@app.get("/", tags=["General"])
def root():
    return {
        "project": "PolypVision",
        "description": "Efficient Polyp Segmentation Using Attention-Based Deep Learning Method",
        "endpoints": {
            "health": "/health",
            "about": "/about",
            "predict": "/predict",
            "metrics": "/metrics",
            "models": "/models",
            "docs": "/docs",
        },
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health():
    available = []
    if is_model_available("attention_unet"):
        available.append("Attention U-Net")
    if is_model_available("unet"):
        available.append("Standard U-Net")

    return {
        "status": "healthy",
        "app_name": "PolypVision Backend",
        "version": "1.1.0",
        "device": "CPU",
        "available_models": available,
    }


@app.get("/about", response_model=AboutResponse, tags=["General"])
def about():
    results = load_evaluation_results()
    unet = results.get("unet", {})
    attention = results.get("attention_unet", {})

    return {
        "title": "PolypVision: Efficient Polyp Segmentation Using Attention-Based Deep Learning",
        "project_goal": (
            "Automated pixel-level colorectal polyp segmentation for academic research "
            "and benchmark evaluation."
        ),
        "methodology": (
            "Attention U-Net architecture featuring attention gates on skip connections, "
            "compared with a standard U-Net baseline."
        ),
        "models": {
            "Standard U-Net": {
                "checkpoint": get_checkpoint_path("unet"),
                "available": is_model_available("unet"),
                "test_dice": unet.get("test_dice") if isinstance(unet, dict) else None,
                "test_iou": unet.get("test_iou") if isinstance(unet, dict) else None,
            },
            "Attention U-Net": {
                "checkpoint": get_checkpoint_path("attention_unet"),
                "available": is_model_available("attention_unet"),
                "test_dice": attention.get("test_dice") if isinstance(attention, dict) else None,
                "test_iou": attention.get("test_iou") if isinstance(attention, dict) else None,
            },
        },
        "metrics": {
            "dice_coefficient": (
                "Dice Similarity Coefficient measures spatial overlap between "
                "the predicted mask and the ground-truth mask."
            ),
            "iou": (
                "Intersection over Union (Jaccard Index) computes overlap area "
                "divided by total union area."
            ),
        },
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.get("/metrics", tags=["Evaluation"])
def get_metrics():
    """Return the saved metrics and epoch histories for both models."""
    results = load_evaluation_results()
    return {
        "source": "ML/results/evaluation_results.json",
        "models": get_all_model_results(results),
        "disclaimer": (
            "These are saved dataset-level evaluation results. They are not "
            "calculated from an individual uploaded image."
        ),
    }


@app.get("/metrics/{model_name}", tags=["Evaluation"])
def get_single_model_metrics(model_name: str):
    aliases = {
        "unet": "Standard U-Net",
        "standard_unet": "Standard U-Net",
        "attention_unet": "Attention U-Net",
    }
    normalized = model_name.lower().replace("-", "_").replace(" ", "_")
    display_name = aliases.get(normalized)
    if display_name is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Unknown model. Use 'unet' or 'attention_unet'.",
        )

    results = load_evaluation_results()
    model_key = "unet" if display_name == "Standard U-Net" else "attention_unet"
    return {
        "model": display_name,
        "results": build_model_result(results.get(model_key)),
    }


@app.get("/models", tags=["Models"])
def get_models():
    return {
        "models": [
            {
                "id": "unet",
                "name": "Standard U-Net",
                "available": is_model_available("unet"),
                "checkpoint": get_checkpoint_path("unet"),
            },
            {
                "id": "attention_unet",
                "name": "Attention U-Net",
                "available": is_model_available("attention_unet"),
                "checkpoint": get_checkpoint_path("attention_unet"),
            },
        ]
    }


@app.post("/predict", response_model=PredictResponse, tags=["Segmentation"])
async def predict(
    file: UploadFile = File(..., description="Colonoscopy image file (JPG, JPEG, PNG)"),
    model_type: str = Form(
        "attention_unet",
        description="Model architecture: 'attention_unet' or 'unet'",
    ),
):
    valid_extensions = (".jpg", ".jpeg", ".png")
    filename = file.filename.lower() if file.filename else "image.jpg"
    if not filename.endswith(valid_extensions):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{filename}'. Please upload a JPG, JPEG, or PNG image.",
        )

    contents = await file.read()
    if len(contents) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size exceeds the 25MB limit.")
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    model_key = model_type.strip().lower()
    if model_key not in {"attention_unet", "unet"}:
        raise HTTPException(
            status_code=400,
            detail="Invalid model_type. Choose 'attention_unet' or 'unet'.",
        )

    if not is_model_available(model_key):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"The selected model '{model_key}' checkpoint is not available.",
        )

    try:
        tensor, original_image, _ = preprocess_image(contents)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to process image: {exc}",
        ) from exc

    try:
        inference = run_inference(tensor, original_image, model_type=model_key)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {exc}",
        ) from exc

    display_name = "Attention U-Net" if model_key == "attention_unet" else "Standard U-Net"
    return {
        "success": True,
        "model_name": display_name,
        "inference_time_ms": inference["inference_time_ms"],
        "input_size": inference["input_size"],
        "mask_base64": inference["mask_base64"],
        "overlay_base64": inference["overlay_base64"],
        "polyp_detected": inference["polyp_detected"],
        "polyp_pixel_count": inference["polyp_pixel_count"],
        "polyp_area_percentage": inference["polyp_area_percentage"],
        "disclaimer": DISCLAIMER_TEXT,
    }
