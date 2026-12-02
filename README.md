# 🍏 IntelliFresh AI

**Visual Produce Inspection, Recognition, and Storage Decision Support**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Computer%20Vision-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

IntelliFresh AI is a Streamlit application for automated visual produce inspection, produce classification, object detection, and storage decision support. It combines pretrained computer-vision models with environmental storage inputs (temperature and humidity), Grad-CAM visual explanations, PDF report generation, and Google Gemini Vision guidance.

---

## Key Capabilities

| Capability | Model / Method | Description |
|---|---|---|
| **Freshness Classification** | **MobileNetV2** | Classifies produce images as **Fresh** or **Stale**. |
| **Produce Identification** | **EfficientNet-B0** | Identifies produce across 76 configured classes. |
| **Object Detection** | **Faster R-CNN (MobileNetV3 Large FPN)** | Detects **Apple**, **Banana**, and **Orange** instances above a configurable confidence threshold. |
| **Visual Explainability** | **Grad-CAM** | Highlights image regions that most influenced the freshness prediction. |
| **Shelf-Life Estimation** | **Rule-Based Engine** | Estimates remaining shelf life using produce baselines, freshness probability, temperature, and humidity. |
| **AI Guidance** | **Google Gemini Vision API** | Provides produce identification, second opinions on borderline results, storage recommendations, and inspection Q&A. |
| **Report Export** | **PDF Generator** | Exports structured inspection results as downloadable PDF reports. |

---

## Architecture

```text
Image + Storage Conditions (Temperature °C, Humidity %)
                          │
           ┌──────────────┴──────────────┐
           ▼                             ▼
     MobileNetV2                  EfficientNet-B0
   (Fresh / Stale)                (Produce Label)
           └──────────────┬──────────────┘
                          ▼
       Google Gemini Vision Guidance (Optional)
                          │
                          ▼
  Shelf-Life Estimation → Grad-CAM → Dashboard / PDF Export
```

---

## Shelf-Life Estimation

In Dual Vision mode, the engine starts from a configured produce baseline (defaulting to **7 days**) and adjusts it using freshness, temperature, and humidity factors:

```text
freshness_factor   = clamp(fresh_probability / 100, 0.03, 1) ^ 1.35
temperature_factor = exp(-0.055 × (temperature_C - 20))
humidity_factor    = exp(-0.012 × abs(humidity_percent - 65))
estimate_days      = clamp(baseline_days × freshness_factor
                           × temperature_factor × humidity_factor, 0.1, 60)
```

---

## Project Structure

```text
intellifresh-ai/
├── .streamlit/config.toml           # Streamlit theme and upload configuration
├── artifacts/freshness/             # Saved training history and baseline metrics
├── services/
│   ├── evaluator.py                 # Evaluation metrics and artifact loader
│   ├── gemini_service.py            # Google Gemini Vision integration
│   ├── gradcam.py                   # MobileNetV2 Grad-CAM visualization
│   ├── pdf_generator.py             # Inspection PDF report generator
│   └── predictor.py                 # MobileNetV2 and EfficientNet-B0 inference
├── tests/                           # Unit, end-to-end, and robustness tests
├── dataset.py                       # Paired image/environment dataset
├── download_dataset.py              # Dataset downloader
├── download_model.py                # Model-weight downloader
├── gradcam.py                       # ResNet50 Grad-CAM
├── multimodal_model.py              # Multimodal ResNet50 architecture
├── prepare_dataset.py               # Dataset audit utilities
├── prepare_freshness.py             # Freshness dataset split generation
├── quality_engine.py                # Quality inference engine
├── recommendation.py                # Storage recommendation logic
├── requirements.txt                 # Project dependencies
├── streamlit_app.py                 # Main Streamlit application
├── train.py                         # Multimodal training script
├── train_freshness.py               # MobileNetV2 fine-tuning script
├── .env.example                     # Environment variable template
└── pytest.ini                       # Test discovery configuration
```

---

## Quickstart

```powershell
# 1. Create and activate a Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Configure environment variables (optional, for Gemini)
Copy-Item .env.example .env

# 4. Run the application
streamlit run streamlit_app.py
```

---

## Testing

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```
