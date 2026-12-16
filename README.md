# PolypVision

**Efficient Polyp Segmentation Using Attention-Based Deep Learning**

PolypVision is an academic research prototype for pixel-level colorectal
polyp segmentation in colonoscopy images. It provides a web interface
for uploading an image, selecting a segmentation model, and viewing the
predicted mask and overlay. It also includes a model-performance
dashboard for comparing a standard U-Net with an Attention U-Net.

> **Academic disclaimer:** PolypVision is intended for educational and
> research evaluation only. It is not a medical device and must not be
> used for clinical diagnosis or treatment decisions.

## Table of contents

-   [Project overview](#project-overview)
-   [Objectives](#objectives)
-   [Features](#features)
-   [Technologies](#technologies)
-   [Dataset](#dataset)
-   [Models](#models)
-   [Project structure](#project-structure)
-   [Evaluation results](#evaluation-results)
-   [Getting started](#getting-started)
-   [Running the application](#running-the-application)
-   [API endpoints](#api-endpoints)
-   [Training and evaluation](#training-and-evaluation)
-   [Dashboard](#dashboard)
-   [Limitations](#limitations)
-   [Future improvements](#future-improvements)

## Project overview

Colorectal polyps are abnormal tissue growths that can be found during
colonoscopy. Image segmentation aims to identify the pixels belonging to
a polyp region.

This project explores deep-learning-based segmentation using two
encoder-decoder architectures:

1.  **Standard U-Net** --- a baseline encoder-decoder network with skip
    connections.
2.  **Attention U-Net** --- an architecture that uses attention gates to
    refine skip features.

The application combines a React frontend with a FastAPI backend and
trained PyTorch models.

## Objectives

-   Prepare and preprocess colonoscopy images and corresponding
    segmentation masks.
-   Train and evaluate Standard U-Net and Attention U-Net models.
-   Compare segmentation quality and computational characteristics.
-   Provide an interface to upload an image and inspect the predicted
    segmentation.
-   Present held-out test metrics and training curves in a performance
    dashboard.

## Features

-   Upload JPG, JPEG, or PNG colonoscopy images.
-   Select Standard U-Net or Attention U-Net for inference.
-   View the original image, predicted binary mask, and overlay.
-   Display prediction details such as mask area and inference time when
    returned by the API.
-   Compare model performance using a dashboard.
-   Visualize training and validation loss, Dice, and IoU histories.
-   Display pixel-level accuracy, precision, recall, and F1 score.

## Technologies

  -----------------------------------------------------------------------
  Area                                Technologies
  ----------------------------------- -----------------------------------
  Frontend                            React, Vite, JavaScript, CSS

  Backend                             Python, FastAPI

  Deep learning                       PyTorch

  Image processing                    NumPy, Pillow, OpenCV (where used
                                      by the implementation)

  Model evaluation                    scikit-learn / custom metric
                                      calculations (as implemented)

  Dataset                             Kvasir-SEG
  -----------------------------------------------------------------------

Check the dependency files in the repository for the exact installed
package versions.

---

## 📦 Dataset & ML Assets

PolypVision uses the **Kvasir-SEG Dataset**, containing 1,000 gastrointestinal polyp images with corresponding pixel-level segmentation masks.

### 1. Official Dataset

- **Dataset:** [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/)
- **Download:** [Download Kvasir-SEG Dataset](https://datasets.simula.no/downloads/kvasir-seg.zip)
- **Research Paper:** [Kvasir-SEG: A Segmented Polyp Dataset](https://doi.org/10.1007/978-3-030-37734-2_37)

### 2. Shared Project ML Assets

Large processed datasets and trained model checkpoints are stored separately from this GitHub repository.

**Google Drive:** (https://drive.google.com/drive/folders/1RPrJ1SXFF9FdNrR8Kxng6l2TukGQTqSF?usp=sharing)

#### Required Files

| File | Description |
|---|---|
| `processed_data.pt` | Preprocessed Kvasir-SEG dataset |
| `unet_baseline_best.pth` | Trained Standard U-Net checkpoint |
| `attention_unet_best.pth` | Trained Attention U-Net checkpoint |

### 3. Dataset Directory Structure

After downloading the required files, arrange them as follows:

```text
ML/
├── data/
│   └── Kvasir-SEG/
│       ├── images/
│       └── masks/
│
├── checkpoints/
│   ├── unet_baseline_best.pth
│   └── attention_unet_best.pth
│
└── processed_data.pt

## Models

### Standard U-Net

The baseline model follows an encoder-decoder structure. Skip
connections transfer spatial features from encoder stages to
corresponding decoder stages.

### Attention U-Net

The Attention U-Net adds attention gates to the skip connections. These
gates use contextual information to weight encoder features before
passing them to the decoder.

Both models were trained using:

-   Loss: Binary Cross-Entropy + Dice loss
-   Optimizer: Adam
-   Learning rate: `0.001`
-   Batch size: `4`
-   Epochs: `10`
-   Input resolution: `128 × 128`

## Project structure

The following is the main project layout based on the current project
organization. Some generated files may appear after preprocessing,
training, or evaluation.

``` text
PolypVision/
├── frontend/
│   ├── public/
│   │   └── samples/
│   └── src/
│       ├── App.jsx
│       ├── App.css
│       └── PerformanceDashboard.css
├── backend/
│   ├── main.py
│   ├── model.py
│   ├── preprocess.py
│   └── schemas.py
├── ML/
│   ├── data/
│   │   └── Kvasir-SEG/
│   │       ├── images/
│   │       └── masks/
│   ├── checkpoints/
│   │   ├── unet_baseline_best.pth
│   │   └── attention_unet_best.pth
│   ├── results/
│   │   └── evaluation_results.json
│   ├── src/
│   │   ├── prepare_dataset.py
│   │   ├── train_baseline_only.py
│   │   ├── train_models.py
│   │   └── evaluate_additional_metrics.py
│   └── processed_data.pt
├── .venv/
└── README.md
```

## Evaluation results

The following values are the recorded results from the current held-out
test evaluation.

  Metric                                      Standard U-Net   Attention U-Net
  ----------------------------------------- ---------------- -----------------
  Accuracy                                            92.81%            90.35%
  Precision                                           80.58%            87.35%
  Recall                                              72.37%            46.23%
  F1 score                                            76.25%            60.46%
  Dice coefficient (recorded test metric)             75.91%            59.62%
  Intersection over Union (IoU)                       66.28%            48.91%
  Parameters                                       1,942,577         1,965,189
  Inference time (recorded)                          8.97 ms           8.87 ms

**Interpretation:** In the current evaluation, Standard U-Net has higher
accuracy, recall, F1 score, Dice, and IoU. Attention U-Net has higher
precision. These results do not demonstrate that the attention model is
better overall; further experimentation may be needed.

Accuracy, precision, recall, and F1 were calculated at pixel level over
the test predictions. The recorded Dice metric is retained from the
model evaluation output; its aggregation method may differ from the
global pixel-level F1 calculation. Therefore, the two values should not
automatically be treated as identical.

Inference time is hardware- and environment-dependent and should be
re-measured when reporting results on another machine.

## Getting started

### Prerequisites

-   Python compatible with the project's installed dependencies
-   Node.js and npm
-   Git
-   The Kvasir-SEG dataset, arranged as described above
-   Trained model checkpoints, or the ability to run the training
    scripts

### 1. Clone the repository

``` bash
git clone <your-repository-url>
cd PolypVision
```

Replace `<your-repository-url>` with the URL of your Git repository.

### 2. Create and activate a Python virtual environment

On Windows PowerShell:

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the execution-policy instructions
appropriate for your machine, or activate the environment from Command
Prompt instead.

### 3. Install backend dependencies

If the backend contains a `requirements.txt` file:

``` powershell
pip install -r .\backend\requirements.txt
```

If dependencies are managed in a different file, install from that file
instead. The exact package versions should be taken from the project's
dependency specification.

### 4. Install frontend dependencies

``` powershell
cd frontend
npm install
cd ..
```

## Running the application

Run the frontend and backend in separate terminals.

### Start the backend

From the project root, activate the virtual environment if it is not
already active:

``` powershell
.\.venv\Scripts\Activate.ps1
cd backend
uvicorn main:app --reload
```

The API should be available at:

``` text
http://127.0.0.1:8000
```

FastAPI interactive documentation is normally available at:

``` text
http://127.0.0.1:8000/docs
```

### Start the frontend

Open another terminal:

``` powershell
cd frontend
npm run dev
```

Open the local URL printed by Vite in the terminal (commonly
`http://localhost:5173`).

## API endpoints

The backend currently exposes the following application routes:

  -------------------------------------------------------------------------
  Method                  Endpoint                  Purpose
  ----------------------- ------------------------- -----------------------
  GET                     `/`                       Root/status route, if
                                                    enabled in the backend

  GET                     `/health`                 Backend health
                                                    information

  GET                     `/about`                  Project and model
                                                    information

  GET                     `/models`                 Available model
                                                    information, if enabled

  GET                     `/metrics`                Evaluation metrics and
                                                    training history

  GET                     `/metrics/{model_name}`   Metrics for a selected
                                                    model, if enabled

  POST                    `/predict`                Run segmentation on an
                                                    uploaded image
  -------------------------------------------------------------------------

The exact response schema and availability of optional routes are
defined by `backend/main.py`. Refer to the running API documentation at
`/docs` for the authoritative route list.

### Example prediction request

The `/predict` endpoint accepts an image upload and a model selection.
The frontend sends the image as multipart form data using the field
`file` and the selected model using `model_type`.

Supported model identifiers in the frontend:

-   `unet`
-   `attention_unet`

## Training and evaluation

Run commands from the project root with the virtual environment
activated.

### Prepare the dataset

``` powershell
python .\ML\src\prepare_dataset.py
```

This creates the processed dataset file used by the training pipeline.
Confirm the script's expected raw-data paths before running it.

### Train the models

``` powershell
python .\ML\src\train_models.py
```

The training script trains the Standard U-Net and Attention U-Net models
and saves the best checkpoints and evaluation outputs to the configured
project directories.

### Calculate additional pixel-level metrics

``` powershell
python .\ML\src\evaluate_additional_metrics.py
```

This evaluates the saved checkpoints on the existing test split and
updates:

``` text
ML/results/evaluation_results.json
```

It does not need to retrain the models.

**Important:** Do not run preprocessing or training merely to view the
dashboard. The dashboard reads the saved evaluation results through the
`/metrics` endpoint.

## Dashboard

The Model Performance dashboard presents:

-   Test Dice and IoU
-   Accuracy, precision, recall, and F1 score
-   Parameter counts and recorded inference time
-   Training and validation loss curves
-   Validation Dice and IoU curves

The dashboard obtains live evaluation data from:

``` text
GET http://127.0.0.1:8000/metrics
```

If the dashboard shows missing values:

1.  Confirm the backend is running.
2.  Open `/metrics` directly and check the JSON response.
3.  Confirm `ML/results/evaluation_results.json` contains the additional
    metric fields.
4.  Confirm the frontend's API base URL matches the backend address.

## Limitations

-   The current experiment uses a specific dataset split and a
    relatively small number of training epochs.
-   Results depend on preprocessing, thresholding, hardware, and
    evaluation implementation.
-   Pixel-level metrics do not by themselves establish clinical
    usefulness.
-   A prediction on one uploaded image is not a substitute for held-out
    dataset evaluation.
-   The prototype has not been established as a clinically validated or
    approved medical device.

## Future improvements

-   Experiment with additional preprocessing and data augmentation.
-   Tune training hyperparameters and train for more epochs where
    appropriate.
-   Investigate why Attention U-Net currently has substantially lower
    recall.
-   Evaluate on additional datasets and external test data.
-   Add more detailed visualizations and per-image error analysis.
-   Improve reproducibility by recording software versions, hardware,
    random seeds, and experiment configurations.

------------------------------------------------------------------------

## Acknowledgements

-   Kvasir-SEG dataset authors and maintainers.
-   The U-Net and Attention U-Net research literature.
-   Open-source contributors to PyTorch, FastAPI, React, and the other
    tools used in this project.

## Project team

**Institution:** Brainware University  
**Programme:** B.Tech in Computer Science and Engineering (Artificial Intelligence & Machine Learning)

### Group members

- Sudipta Chakraborty
- Bristi Mahanta
- Shibnath Sahoo
- Islam Toufik Mahidul

### Project supervisor

We sincerely thank **Mr. Subhajit Das** for his guidance, valuable suggestions, and support throughout the development of this project.

### Repository

- **GitHub repository:** https://github.com/sudipta396/PolypVision

---

*PolypVision is a final-year academic project developed at Brainware University.*
