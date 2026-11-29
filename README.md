# IntelliFresh AI

Streamlit application for visual produce inspection, produce recognition, object detection, and storage decision support. The app combines pretrained computer-vision models with user-entered temperature and humidity. Optional Google Gemini features provide image-based guidance when configured.

> **Scope:** This application does not test food safety, pathogens, or toxins. Its shelf-life result in Dual Vision mode is a rule-based estimate, not a measured value or a trained regression prediction.

## What runs in the app

| Capability | Model or method | How it is used |
|---|---|---|
| Freshness classification | **MobileNetV2** | Classifies an image as Fresh or Stale. |
| Produce identification | **EfficientNet-B0** | Selects one label from the model's 76 configured produce classes. |
| Object detection | **Faster R-CNN with MobileNetV3 Large FPN** | Uses TorchVision COCO weights; the interface displays Apple, Banana, and Orange detections above the chosen confidence threshold. |
| Shelf-life estimate | **Application rule** | In Dual Vision mode, adjusts a produce baseline using MobileNetV2's Fresh probability and the entered temperature and humidity. This is not a trained regression model. |
| Optional visual guidance | **Google Gemini Vision API** | Can provide image-based produce identification, a second opinion on borderline freshness results, storage guidance, batch summaries, and inspection Q&A. An API key is optional. |
| Research model | **Multimodal ResNet50 source code** | The architecture and trainer are included, but this repository does not include a trained checkpoint. It is not an active prediction model in the deployed app. |

### Shelf-life rule

The app starts from a configured produce baseline (7 days when no baseline matches), then applies freshness, temperature, and humidity factors:

```text
freshness_factor   = clamp(fresh_probability / 100, 0.03, 1) ^ 1.35
temperature_factor = exp(-0.055 × (temperature_C - 20))
humidity_factor    = exp(-0.012 × abs(humidity_percent - 65))
estimate_days      = clamp(baseline_days × freshness_factor
                            × temperature_factor × humidity_factor,
                            0.1, 60)
```

The values are user-entered conditions and fixed application coefficients. They are not sensor readings or coefficients learned from observed shelf-life experiments.

## Inspection flow

```text
Image + entered storage conditions
              │
       ┌──────┴─────────┐
       ▼                ▼
MobileNetV2         EfficientNet-B0
Fresh / Stale       Produce label
       └──────┬─────────┘
              ▼
Optional Gemini second opinion and visual storage guidance
              │
              ▼
Shelf-life rule → Grad-CAM visualization → result / export
```

Images are resized and normalized for the selected model. A classifier returns the highest-scoring class; that class score is not benchmark accuracy or a calibrated real-world probability. Grad-CAM visualizes influential image regions but does not establish that a highlighted region is a defect. Gemini is an optional external API integration: when enabled, the relevant image and prompt context are sent to Google's service.

## Repository structure

```text
intellifresh-ai/
├── .streamlit/
│   └── config.toml                 # Streamlit appearance and upload-size limit
├── artifacts/
│   └── freshness/
│       ├── baseline_validation.json # Saved Fresh/Stale evaluation report
│       └── history.json             # Saved epoch-level training history
├── services/
│   ├── __init__.py
│   ├── evaluator.py                 # Reads saved metrics and computes evaluation metrics
│   ├── gemini_service.py            # Optional Gemini image/guidance features
│   ├── gradcam.py                   # MobileNetV2 Grad-CAM visualization
│   ├── pdf_generator.py             # Inspection PDF reports
│   └── predictor.py                 # MobileNetV2 and EfficientNet-B0 loading/inference
├── tests/
│   ├── test_application_suite.py
│   ├── test_end_to_end_pipeline.py
│   ├── test_robustness.py
│   └── test_training_pipeline.py
├── dataset.py                       # Paired image/environment research dataset
├── download_dataset.py              # Download Freshness44 for training
├── download_model.py                # Optional local model-weight downloader
├── gradcam.py                       # Research ResNet50 Grad-CAM
├── multimodal_model.py              # Research ResNet50 model definitions
├── prepare_dataset.py               # Dataset audit utilities
├── prepare_freshness.py             # Freshness image audit and split generation
├── quality_engine.py                # Optional research-checkpoint inference
├── recommendation.py                # Local/Gemini storage recommendation path
├── requirements.txt                 # Runtime and training dependencies
├── streamlit_app.py                 # Main application and UI orchestration
├── train.py                         # Research multimodal/image-only training
├── train_freshness.py               # Fresh/Stale MobileNetV2 fine-tuning
├── .env.example                     # Safe placeholder environment configuration
├── .gitignore                       # Excludes local/private and generated files
├── pytest.ini                       # Test discovery settings
└── README.md                        # Project, setup, and deployment guide
```

Model checkpoints are intentionally **not committed**. During startup, the app downloads the MobileNetV2 and EfficientNet-B0 assets from their configured public Hugging Face repositories. TorchVision downloads Faster R-CNN COCO weights when its detection feature is first used. Downloads require outbound network access. The optional local `models/` folder is ignored by Git and is not required for deployment.

The former Flask application, its templates, and its Flask-specific static assets are not part of the supported Streamlit app. The ignored local `hf-space/` copy is not referenced or needed by the root application and is not included in the repository.

## Run locally

Use Python 3.12 for consistency with Streamlit Community Cloud:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The first launch downloads model weights and may take longer. If the sidebar reports **Visual diagnostic only**, expand **Model loading details** to see whether a checkpoint, dependency, or network download failed.

## Deploy to Streamlit Community Cloud

1. Push the reviewed source to a GitHub repository.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from that repository and branch.
3. Set the entry point to `streamlit_app.py` and select **Python 3.12** in advanced settings.
4. Deploy. The root `requirements.txt` installs the CPU PyTorch wheels and application dependencies; model files download at runtime.
5. Gemini is optional. To enable it, add the following in the Streamlit app's **Secrets** settings:

   ```toml
   GEMINI_API_KEY = "your-key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```

Never commit a real API key, `.env`, or `.streamlit/secrets.toml`. Without a Gemini key, local fallback guidance remains available.

## Tests

Run the test suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

Tests check application helpers, model/dataset behavior, missing or invalid inputs, and training utilities. Passing tests verifies software behavior; it does not establish model accuracy or real-world generalization.

## Saved evaluation files

- `artifacts/freshness/baseline_validation.json` records accuracy **83.66%** and macro F1 **83.65%** over 4,087 examples. Its artifact does not identify the dataset split.
- `artifacts/freshness/history.json` records epoch 9 validation accuracy **98.87%** and validation macro F1 **98.86%**. It does not identify its run, dataset, or split.

These are separate artifacts without sufficient shared provenance to treat them as comparable results or combine them into one performance claim. The epoch history is not proof of performance on an independent real-world test set.

## GitHub exclusions

`.gitignore` keeps local secrets, datasets, generated files, model checkpoints, private reference materials, and Markdown files other than the root `README.md` out of new commits. Review `git status --short` and the staged diff before committing; ignore rules do not erase files from existing Git history.
