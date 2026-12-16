# PolypVision

### Efficient Polyp Segmentation Using Attention-Based Deep Learning

An AI-based polyp segmentation project using U-Net and Attention U-Net architectures to identify and segment colorectal polyps from colonoscopy images.

---

## 1. Project Overview

PolypVision is a deep learning-based research project focused on automatic polyp segmentation in colonoscopy images.

The project explores the application of Attention U-Net to improve segmentation performance by highlighting relevant image regions and learning important spatial features.

This project is developed as a final-year academic project at Brainware University.

**Note:** This project is an academic research prototype and is not intended for clinical diagnosis or medical decision-making.

## 2. Project Objectives

- Develop an automated polyp segmentation system.
- Implement and evaluate a baseline U-Net model.
- Implement an Attention U-Net architecture.
- Compare model performance using segmentation metrics.
- Build a web-based interface for image upload and segmentation visualization.
- Explore the effectiveness of attention mechanisms in medical image segmentation.

## 3. Key Features

- Upload colonoscopy images.
- Automatic polyp segmentation.
- Attention-based deep learning model.
- Segmentation mask visualization.
- Model performance comparison.
- Interactive web-based frontend.
- Backend API for image processing and prediction.

## 4. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python, JavaScript |
| Frontend | React.js, Vite, HTML, CSS |
| Backend | Python, FastAPI |
| Deep Learning | PyTorch |
| Image Processing | NumPy, Pillow, OpenCV |
| Evaluation | Scikit-learn, Custom Metrics |
| Dataset | Kvasir-SEG |
| Development Tools | VS Code, Jupyter Notebook, Git, GitHub |

## 5. Dataset

**Dataset:** Kvasir-SEG

Kvasir-SEG is a publicly available dataset containing gastrointestinal polyp images and their corresponding segmentation masks.

The dataset is used for training, validation, and evaluation of the segmentation models.

Dataset: https://datasets.simula.no/kvasir-seg/

The raw dataset and trained model checkpoints are not included in this repository because of their size.

## 6. Deep Learning Models

Two segmentation architectures are implemented:

### A. U-Net (Baseline Model)

U-Net is a convolutional neural network architecture widely used for biomedical image segmentation.

It consists of:
- Encoder
- Bottleneck
- Decoder
- Skip connections

### B. Attention U-Net

Attention U-Net extends the standard U-Net architecture by incorporating attention gates.

These gates help the network focus on relevant image regions and suppress less useful features during segmentation.

## 7. Model Performance

The following table presents the recorded evaluation results.

| Evaluation Metric | U-Net | Attention U-Net |
|---|---:|---:|
| Accuracy | 92.81% | 90.35% |
| Precision | 80.58% | 87.35% |
| Recall | 72.37% | 46.23% |
| F1-Score | 76.25% | 60.46% |
| Dice Score | 75.91% | 59.62% |
| IoU | 66.28% | 48.91% |
| Parameters | 1,942,577 | 1,965,189 |
| Inference Time | 8.97 ms | 8.87 ms |

*Note: These are the recorded experimental results for this project. Performance may vary depending on the dataset, preprocessing, and execution environment.*

## 8. Project Structure

```text
PolypVision/
│
├── ML/
│   ├── notebooks/
│   ├── results/
│   └── src/
│       ├── models.py
│       ├── metrics.py
│       ├── prepare_dataset.py
│       ├── train_models.py
│       ├── train_baseline_only.py
│       └── evaluate_additional_metrics.py
│
├── backend/
│   ├── main.py
│   ├── model.py
│   ├── preprocess.py
│   ├── schemas.py
│   ├── requirements.txt
│   └── samples/
│
├── frontend/
│   ├── public/
│   ├── src/
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
│
├── tests/
│   └── test_api.py
│
├── .gitignore
├── LICENSE
└── README.md
```

## 9. Installation and Setup

### Prerequisites

- Python 3.10 or later
- Node.js and npm
- Git
- VS Code (recommended)

### Step 1: Clone the Repository

```bash
git clone https://github.com/SHIBA-96S/PolypVision.git
cd PolypVision
```

### Step 2: Backend Setup

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the backend:

```bash
uvicorn main:app --reload
```

### Step 3: Frontend Setup

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL displayed by Vite in your browser.

## 10. Machine Learning Workflow

The machine learning workflow includes:

1. Dataset exploration.
2. Image preprocessing.
3. Data augmentation.
4. U-Net model implementation.
5. Attention U-Net implementation.
6. Model training.
7. Model evaluation.
8. Performance comparison.

The notebooks inside `ML/notebooks/` document the major stages of the experimental workflow.

## 11. Important Model Files

The following trained files may be required for model inference:

- `processed_data.pt`
- `unet_baseline_best.pth`
- `attention_unet_best.pth`

These files are not included in the Git repository. They must be obtained separately and placed in the appropriate project directories before running the corresponding model workflows.

## 12. Limitations and Future Improvements

### Current Limitations

- Performance depends on dataset quality and diversity.
- Segmentation performance varies across different images.
- Trained checkpoints and raw datasets are maintained separately.
- Further validation is required before any real-world medical application.

### Future Improvements

- Improve segmentation accuracy and generalization.
- Experiment with advanced attention mechanisms.
- Evaluate on additional medical image datasets.
- Optimize inference speed and model size.
- Improve the frontend visualization and user experience.

## 13. Project Team

This is a collaborative final-year academic project developed by:

1. Sudipta Chakraborty
2. Bristi Mahanta
3. Shibnath Sahoo
4. Islam Toufik Mahidul

**Project Supervisor:** Mr. Subhajit Das

**Institution:** Brainware University

## 14. Acknowledgement

We express our sincere gratitude to our project supervisor, Mr. Subhajit Das, for his guidance and support throughout the development of this project.

We also acknowledge Brainware University for providing the academic environment and resources required to complete this work.

## 15. Original Group Repository

This individual repository maintains a copy of the collaborative project for personal development history and portfolio purposes.

Original group repository:

https://github.com/sudipta396/PolypVision

---

**PolypVision – Efficient Polyp Segmentation Using Attention-Based Deep Learning**

Developed as a Final-Year Academic Project at Brainware University.