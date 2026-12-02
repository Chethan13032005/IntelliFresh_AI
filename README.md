# 🍏 IntelliFresh AI

**Visual Produce Inspection, Recognition, and Storage Decision Support**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Computer%20Vision-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

IntelliFresh AI is a Streamlit web application for visual produce inspection, produce classification, object detection, and storage decision support. It combines pretrained computer-vision models with user-entered storage conditions (temperature and humidity), Grad-CAM visual explanations, PDF report generation, and optional Google Gemini Vision guidance.

> **Scope & Limitations:** This application does **not** test for food safety, pathogens, or toxins. In Dual Vision mode, the shelf-life output is a **rule-based estimate** derived from user-entered conditions and model scores—not a measured value or a trained regression prediction.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Architecture & Inspection Flow](#architecture--inspection-flow)
- [Shelf-Life Estimation Rule](#shelf-life-estimation-rule)
- [Project Structure](#project-structure)
- [Run Locally](#run-locally)
- [Deploy to Streamlit Community Cloud](#deploy-to-streamlit-community-cloud)
- [Testing](#testing)
- [Saved Evaluation Artifacts](#saved-evaluation-artifacts)
- [Repository Hygiene](#repository-hygiene)

---

## Key Capabilities

| Capability | Model / Method | Description |
|---|---|---|
| **Freshness Classification** | **MobileNetV2** | Classifies a produce image as **Fresh** or **Stale**. |
| **Produce Identification** | **EfficientNet-B0** | Predicts a produce label across 76 configured produce classes. |
| **Object Detection** | **Faster R-CNN (MobileNetV3 Large FPN)** | Uses TorchVision COCO weights to detect **Apple**, **Banana**, and **Orange** above a configurable confidence threshold. |
| **Visual Explainability** | **Grad-CAM** | Highlights image regions that most influenced the MobileNetV2 freshness prediction. |
| **Shelf-Life Estimation** | **Rule-Based Engine** | In Dual Vision mode, adjusts a produce baseline using MobileNetV2's Fresh probability and user-entered temperature and humidity. |
| **AI Guidance (Optional)** | **Google Gemini Vision API** | Provides image-based produce identification, second opinions on borderline freshness results, storage guidance, batch summaries, and inspection Q&A. |
| **Report Export** | **PDF Generator** | Exports structured inspection results as downloadable PDF reports. |
| **Research Code** | **Multimodal ResNet50** | Architecture and training scripts are included for research; no trained checkpoint is bundled or active in the deployed app. |

---

## Architecture & Inspection Flow

```text
Image + User-Entered Storage Conditions (Temperature °C, Humidity %)
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
           MobileNetV2                  EfficientNet-B0
         (Fresh / Stale)                (Produce Label)
                 └──────────────┬──────────────┘
                                ▼
       Optional Google Gemini Second Opinion & Storage Guidance
                                │
                                ▼
     Rule-Based Shelf-Life Estimate → Grad-CAM → Dashboard / PDF Export
```

- Images are resized and normalized for each model.
- Classifier outputs represent the highest-scoring class, not benchmark accuracy or calibrated real-world probabilities.
- Grad-CAM highlights influential regions for model interpretability but does not guarantee defect localization.
- When Gemini is enabled, the uploaded image and prompt context are sent to Google's API.

---

## Shelf-Life Estimation Rule

In Dual Vision mode, the app starts from a configured produce baseline (defaulting to **7 days** when no specific baseline matches) and applies freshness, temperature, and humidity factors:

```text
freshness_factor   = clamp(fresh_probability / 100, 0.03, 1) ^ 1.35
temperature_factor = exp(-0.055 × (temperature_C - 20))
humidity_factor    = exp(-0.012 × abs(humidity_percent - 65))
estimate_days      = clamp(baseline_days × freshness_factor
                           × temperature_factor × humidity_factor, 0.1, 60)
```

These values use user-entered conditions and fixed application coefficients rather than sensor readings or coefficients learned from shelf-life experiments.

---

## Project Structure

```text
intellifresh-ai/
├── .streamlit/
│   └── config.toml                  # Streamlit theme and upload-size configuration
├── artifacts/
│   └── freshness/
│       ├── baseline_validation.json # Saved Fresh/Stale evaluation report
│       └── history.json             # Saved epoch-level training history
├── services/
│   ├── __init__.py
│   ├── evaluator.py                 # Evaluation metrics and saved artifact loader
│   ├── gemini_service.py            # Optional Google Gemini Vision integration
│   ├── gradcam.py                   # MobileNetV2 Grad-CAM visualization
│   ├── pdf_generator.py             # Inspection PDF report generator
│   └── predictor.py                 # MobileNetV2 and EfficientNet-B0 inference
├── tests/
│   ├── test_application_suite.py
│   ├── test_end_to_end_pipeline.py
│   ├── test_robustness.py
│   └── test_training_pipeline.py
├── dataset.py                       # Paired image/environment research dataset
├── download_dataset.py              # Freshness44 dataset downloader
├── download_model.py                # Optional local model-weight downloader
├── gradcam.py                       # Research ResNet50 Grad-CAM
├── multimodal_model.py              # Research ResNet50 model definitions
├── prepare_dataset.py               # Dataset audit utilities
├── prepare_freshness.py             # Freshness image audit and split generation
├── quality_engine.py                # Optional research-checkpoint inference
├── recommendation.py                # Local and Gemini storage recommendation logic
├── requirements.txt                 # Runtime and training dependencies
├── streamlit_app.py                 # Main Streamlit application entry point
├── train.py                         # Research multimodal/image-only training
├── train_freshness.py               # Fresh/Stale MobileNetV2 fine-tuning
├── .env.example                     # Safe placeholder environment variables
├── .gitignore                       # Excludes secrets, datasets, and checkpoints
├── pytest.ini                       # Test discovery configuration
└── README.md                        # Project documentation
```

> **Note on Model Weights:** Model checkpoints are intentionally **not committed** to Git. At startup, the app downloads MobileNetV2 and EfficientNet-B0 assets from their configured public Hugging Face repositories, and TorchVision downloads Faster R-CNN COCO weights on first use. Outbound network access is required.

---

## Run Locally

Use **Python 3.12** for parity with Streamlit Community Cloud:

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. (Optional) Configure Gemini API key
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY

# 4. Launch the app
streamlit run streamlit_app.py
```

The first launch downloads model weights and may take a moment. If the sidebar shows **Visual diagnostic only**, expand **Model loading details** to inspect any checkpoint, dependency, or network errors.

---

## Deploy to Streamlit Community Cloud

1. **Push** this repository to GitHub (ensure `.env`, `.streamlit/secrets.toml`, and `.pth` files are not committed).
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app** and select:
   - **Repository:** `Chethan13032005/IntelliFresh_AI`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
4. Open **Advanced settings** and select **Python 3.12**.
5. *(Optional)* To enable Google Gemini features, open **App settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
   Without a Gemini key, the app continues to work using local fallback storage recommendations.
6. Click **Deploy**. Streamlit Cloud will install `requirements.txt` and download the required model weights at runtime.

---

## Testing

Run the full test suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

Tests verify application helpers, model/dataset behavior, invalid-input handling, and training utilities. Passing tests confirms software behavior, not real-world model accuracy.

---

## Saved Evaluation Artifacts

- `artifacts/freshness/baseline_validation.json` records **83.66%** accuracy and **83.65%** macro F1 across 4,087 examples (dataset split not specified in the artifact).
- `artifacts/freshness/history.json` records epoch 9 validation accuracy **98.87%** and macro F1 **98.86%** (run, dataset, and split not specified).

These artifacts do not share sufficient provenance to be compared directly or treated as independent real-world test-set performance.

---

## Repository Hygiene

`.gitignore` excludes local secrets (`.env`, `.streamlit/secrets.toml`), datasets, generated artifacts, model checkpoints (`.pth`), and private notes. Always check `git status --short` before committing.
