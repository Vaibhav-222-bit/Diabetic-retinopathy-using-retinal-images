
# Diabetic Retinopathy Detection Using Retinal Images

An AI-powered diabetic retinopathy screening prototype that analyzes retinal fundus images using deep learning and provides visual explanations and supporting clinical information.

## Overview

Diabetic Retinopathy (DR) is an eye complication associated with diabetes that can lead to vision impairment if not identified and managed early.

This project explores automated DR severity classification using the **RMT (VisRetNet) deep learning architecture**, combined with Explainable AI (XAI) and Retrieval-Augmented Generation (RAG).

The system aims to support retinal image analysis by combining deep learning predictions, visual explanations, and relevant clinical knowledge.

## Key Features

- **Deep Learning Classification:** RMT-based retinal image classification.
- **Explainable AI:** Grad-CAM heatmap visualizations to highlight image regions influencing predictions.
- **Clinical Knowledge Retrieval:** RAG pipeline using Sentence Transformers and FAISS.
- **Interactive Interface:** Gradio-based application for image analysis.
- **PDF Report Generation:** Generate screening reports with prediction and visualization information.
- **Model Evaluation:** Training histories, evaluation metrics, and model comparisons.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, TorchVision |
| Model Architecture | RMT / VisRetNet |
| Image Processing | OpenCV, Pillow |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Explainability | Grad-CAM |
| RAG | Sentence Transformers, FAISS |
| Interface | Gradio |
| PDF Generation | ReportLab |

## Project Structure

```text
DR_Project/
├── data/
│   └── knowledge_base/
├── external/
│   └── RMT/
├── notebooks/
├── outputs/
│   └── rag_index/
├── reports/
│   └── assets/
├── src/
│   ├── app.py
│   ├── inference.py
│   ├── model.py
│   ├── explainability.py
│   ├── rag_pipeline.py
│   ├── pdf_report.py
│   └── train_rmt_t_v2.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Vaibhav-222-bit/Diabetic-retinopathy-using-retinal-images.git

cd Diabetic-retinopathy-using-retinal-images
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

## Running the Application

Run the Gradio application using:

```bash
python src/app.py
```

Ensure that the required model checkpoint, dataset paths, and knowledge-base files are configured before running the application.

## Dataset and Model Weights

Dataset files, trained model checkpoints, and virtual environments are excluded from this repository to avoid uploading large files.

The required datasets and trained weights must be obtained separately and configured according to the project source code.

## Model Evaluation

The repository includes training histories, evaluation metrics, and model comparison results under the `outputs/` directory.

These results can be used to analyze model performance and compare different deep learning architectures.

## Disclaimer

This project is intended for educational and research purposes. It is not a substitute for professional ophthalmological examination, diagnosis, or medical advice.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
