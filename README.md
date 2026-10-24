# AgroVision AI — Crop Disease Detection System

A beginner-friendly Streamlit project for local Windows/VS Code inference using a published, fine-tuned crop-leaf disease classifier. It does **not** train a model and does not require Colab, a GPU, paid APIs, or a notebook.

## Important model details

- **Model:** [`Khawajaa/plant-disease-detector`](https://huggingface.co/Khawajaa/plant-disease-detector)
- **Architecture:** EfficientNet-B4, fine-tuned for 38 PlantVillage classes across 14 crop species.
- **Framework:** PyTorch / torchvision.
- **License:** The model card lists MIT. Review the upstream repository and dependency licenses before redistribution.
- **Weights:** downloaded on first prediction to a local Hugging Face cache. Internet is required for this first download; later use can work offline while the cached checkpoint and architecture source remain available.
- **Size:** the model card reports about 18.5 million parameters; checkpoint download size can vary. Keep several hundred MB free for Python dependencies, cached weights and temporary files.
- **Reported metrics:** the model card reports 98.68% top-1 accuracy, 98.75% balanced accuracy, macro F1 0.9864 and 99.99% top-5 accuracy on its held-out PlantVillage test split. These are publisher-reported benchmark results, not results measured by this app and not expected accuracy on farm photos.

**Known limitation:** PlantVillage imagery uses relatively controlled backgrounds. Photos from actual fields can be harder. This classifier always selects from its 38 known classes and may produce a misleading score for non-leaf or unfamiliar images. Do not make pesticide or crop-loss decisions from this app alone.

## Project files

```text
AgroVision_AI/
├── app.py
├── predict.py
├── model_utils.py
├── disease_information.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Windows + VS Code setup

Install Python 3.11 or 3.12 (64-bit) and VS Code. Python 3.13 can have compatibility issues with some PyTorch/torchvision wheels, so Python 3.11 is the safer choice for this project.

Open the `AgroVision_AI` folder in VS Code, then select **Terminal → New Terminal**.

### 1. Create a virtual environment

```powershell
py -3.11 -m venv .venv
```

If `py -3.11` is not found, install Python 3.11 from https://www.python.org/downloads/ and enable **Add Python to PATH** during setup.

### 2. Activate it

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use this for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Or use Command Prompt terminal:

```bat
.venv\Scripts\activate.bat
```

### 3. Update pip and install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch CPU wheels are sufficient. No GPU setup is required. Installation may take several minutes and use substantial disk space.

### 4. Start the dashboard

```powershell
python -m streamlit run app.py
```

The dashboard should open in your browser, usually at `http://localhost:8501`. Keep the terminal open while using it.

### 5. Run a real prediction

1. Open **Disease Scanner**.
2. Upload a clear JPG or PNG leaf image.
3. Click **Analyse leaf**.
4. On first use, the app downloads the checkpoint and architecture source. Wait for it to finish.
5. Review the predicted class, score, top-three classes and cautious guidance.

No model is bundled in the ZIP. This avoids a very large download attachment; first prediction needs internet. After the first successful download, keep the cache intact for offline inference.

## Troubleshooting

### `py -3.11` is not recognized
Install Python 3.11 (64-bit) and restart VS Code. Check with `py --list`.

### `Activate.ps1 cannot be loaded`
Run the process-only execution-policy command above, or switch terminal profile to Command Prompt and use `.venv\Scripts\activate.bat`.

### `pip install` fails or Torch/torchvision versions conflict
Use Python 3.11 64-bit, delete `.venv`, recreate it, then install again. Avoid mixing packages from global Python and the virtual environment.

```powershell
deactivate
Remove-Item -Recurse -Force .venv
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Model download fails
Check internet access, firewall/proxy settings and available disk space. Restart Streamlit and click Analyse again. The model cache is under your Windows user profile in `.cache\agrovision_ai` (Hugging Face may create subfolders inside it).

### `state_dict` keys do not match
The upstream repository can change. This project downloads the architecture source from the upstream GitHub `main` branch, so upstream changes may affect compatibility. If this happens, use the model card's linked code revision and checkpoint together; do not randomly change `strict=True` to hide the mismatch.

### Port 8501 is already in use
```powershell
python -m streamlit run app.py --server.port 8502
```

### Dashboard loads but prediction seems wrong
Use a sharp photo of a single leaf and treat the output as a screening suggestion only. The model has not been validated here on your farm's conditions or local crop varieties.

## Verification status

- The source files and setup instructions are generated for this project.
- The model source and model card were checked during project selection.
- This environment has **not** run your Windows installation, downloaded the checkpoint, or executed a live prediction. Run the steps above to verify it on your machine.
- The benchmark numbers shown are from the upstream model card, not a local evaluation run.


## Important model coverage note
The configured pretrained model currently has 38 PlantVillage-style classes. Its supported crop/disease classes are listed in the Dataset Explorer page and in `model_utils.py` (`CLASS_NAMES`). The dashboard does **not** claim that crops outside those classes can be diagnosed. In particular, mango, rice, wheat, cotton, chilli and banana are not supported by this model. Adding those crops requires obtaining a suitable labelled dataset, training or sourcing a compatible model, and evaluating it before claiming support.

## Run locally
From the project folder in the VS Code terminal, activate your existing virtual environment and run:
`python -m streamlit run app.py`

The first model load needs an internet connection. After the model and required files are cached, inference can work offline subject to your environment and cached dependencies.


## Grad-CAM in the Disease Scanner

After analysing a leaf, open **AI explanation → Generate Grad-CAM visual explanation** in the Disease Scanner report. Adjust the overlay opacity, generate the heatmap, compare the heatmap and overlay, and download the overlay PNG.

Grad-CAM uses gradients from the last convolutional layer exposed by the loaded model. It highlights regions that influence a class score; it is not a pixel-level disease segmentation and cannot prove that highlighted tissue is infected.

### Important after updating the code

Stop Streamlit with `Ctrl+C` and restart it after replacing `model_utils.py` or `gradcam.py`. This ensures the cached model is rebuilt. The model must be constructed outside `torch.inference_mode()` for gradient-based explanations to work.

### Grad-CAM troubleshooting

If Grad-CAM fails:
1. Restart Streamlit completely (`Ctrl+C`, then `python -m streamlit run app.py`).
2. Try a clear RGB JPG/PNG leaf image and analyse it again.
3. Read the full error displayed below the Grad-CAM control. Some custom model architectures may not expose a convolutional layer suitable for standard Grad-CAM.
4. Normal prediction and Grad-CAM are separate operations; a successful prediction does not guarantee that every architecture supports Grad-CAM.

### Dashboard charts

- Disease Scanner: top-three prediction bar chart for the current uploaded image.
- Dataset Explorer: bar chart of configured model labels per crop. This is **class coverage**, not a count of dataset images or a performance metric.
- Model & Metrics: publisher-reported benchmark values are explicitly labelled as external results. Project-specific metrics remain “NOT YET MEASURED” until generated from a held-out test dataset.
