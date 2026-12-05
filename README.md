# 🌿 AgroVision AI — Crop Disease Detection System

A beginner-friendly college project: a Streamlit dashboard that classifies plant-leaf photos with a **real pretrained crop-disease model**, running **locally on the CPU** (no Google Colab, GPU, Drive, notebooks, cloud training or paid APIs).

> ⚠️ **Predictions are not a definitive agricultural diagnosis.** Always confirm with a qualified local agricultural expert.

---

## 1. The model (verified from its public model card)

| Item | Detail |
|---|---|
| Model | `linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification` on Hugging Face |
| Link | https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification |
| Architecture | MobileNetV2 (fine-tuned from `google/mobilenet_v2_1.0_224`) |
| Format | PyTorch weights, loaded with Hugging Face `transformers` (not TensorFlow/Keras) |
| Classes | 38 PlantVillage classes (14 crops; healthy + diseased). Labels are read from the model's own `config.json`, never hardcoded |
| Training data | Kaggle "New Plant Diseases Dataset" (a version of PlantVillage), per the model card |
| Reported metrics | Accuracy 0.9541, cross-entropy loss 0.15 — **self-reported by the author, not reproduced here** |
| License | Listed as **"other"** on Hugging Face (terms unclear). This project does **not** redistribute the weights; they are downloaded from the source. Check the terms before any commercial use or redistribution |

**Weights are not bundled.** They are downloaded once on first run (needs internet, about a few tens of MB at most — the exact size is shown on the Hugging Face *Files* tab). After that, everything works **offline**.

**Honest limits:** the model only knows 14 crops, was trained on mostly plain-background lab-style images, and has no "not a leaf" class. Real field photos will often be less accurate.

---

## 2. Requirements

- Windows 10/11, **64-bit Python 3.10, 3.11 or 3.12** (install from python.org and tick *Add python.exe to PATH*)
- VS Code with the *Python* extension
- About **2 GB free disk space** (PyTorch is the big download) and internet for the first setup only
- No GPU needed

## 3. Project structure — where every file goes

```
AgroVisionAI/                  <- the project folder you open in VS Code
├── app.py                     Streamlit dashboard (all 4 pages)
├── predict.py                 Image validation, quality checks, real inference
├── model_utils.py             Model download/loading, label parsing
├── disease_information.py     General disease info, prevention, cautious next steps
├── evaluate_local.py          OPTIONAL: measure the model on your own labelled images
├── selftest.py                Checks that need no model (parsing, validation)
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/config.toml     Forest-green theme + upload limit
├── models/                    Model files are downloaded here automatically
├── results/                   evaluate_local.py writes its results here
└── data/dataset/              OPTIONAL: your labelled images for evaluation
```

## 4. Setup on Windows (VS Code terminal)

Open VS Code → **Terminal → New Terminal** (PowerShell). Type these one at a time.

```powershell
# 1. Create the project folder and open it in VS Code
mkdir C:\Projects\AgroVisionAI
cd C:\Projects\AgroVisionAI
code .
```
Now copy all project files into this folder (keep the structure above), and use the VS Code terminal inside it.

```powershell
# 2. Create the virtual environment
python -m venv venv

# 3. Activate it (you should see (venv) at the start of the prompt)
venv\Scripts\Activate.ps1

# 4. Install dependencies (takes a few minutes; PyTorch is large)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 5. Check the parts that need no model
python selftest.py

# 6. Download the model (internet needed once)
python model_utils.py

# 7. Optional: test one image from the command line
python predict.py "C:\Users\YourName\Pictures\leaf.jpg"

# 8. Launch the dashboard
python -m streamlit run app.py
```
The browser opens at http://localhost:8501. In VS Code, press `Ctrl+Shift+P` → *Python: Select Interpreter* → choose the one inside `venv`.

> You can skip step 6: if the model is missing, the dashboard shows a **Download model now** button.

Next time: open the folder, run `venv\Scripts\Activate.ps1`, then `python -m streamlit run app.py`.

## 5. Using the dashboard

1. **Diagnose** – upload a leaf photo → crop/condition, confidence, top-3 chart, quality warnings, disease info, prevention, cautious next steps.
2. **Model Performance** – shows the author's *self-reported* accuracy/loss with caveats. Precision/recall/F1/confusion matrix say **"not yet measured"** until you run `evaluate_local.py`.
3. **Dataset Explorer** – the 38 classes (from the model config), crop and healthy/diseased charts, search/filter, optional local dataset counts.
4. **Methodology** – pipeline, model facts, thresholds, limitations, future work.

Safeguards: unreadable/corrupt/empty/oversized/tiny images are rejected with a message; a missing or broken model shows a setup panel instead of crashing; confidence below 60% is flagged unreliable; close top-two scores are flagged ambiguous; blur/dark/low-green warnings are shown.

## 6. Optional: measure real metrics yourself

Put labelled images in `data/dataset/<class_label>/` (folder names equal to the class labels, e.g. `Tomato___Late_blight`; see the Dataset Explorer for exact names), then:
```powershell
python evaluate_local.py --max-per-class 50
```
Results are saved to `results/evaluation_results.json` and appear on the Model Performance page. Note: PlantVillage images overlap the training data, so that is **not** an independent test.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `venv\Scripts\Activate.ps1 cannot be loaded… running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, or use `venv\Scripts\activate.bat` in a Command Prompt |
| `'streamlit' is not recognized` | Always use `python -m streamlit run app.py` with `(venv)` active |
| `No matching distribution found for torch` | Python is too new/old or 32-bit. Install 64-bit Python 3.11 or 3.12, recreate `venv` |
| `ModuleNotFoundError` | Venv not active or install incomplete: activate it, rerun `python -m pip install -r requirements.txt` |
| Model download fails | Check internet/VPN/firewall/free space, then rerun `python model_utils.py`. On a college network try a mobile hotspot |
| "Model failed to load" / corrupted | Delete `models\plant_disease_mobilenetv2`, run `python model_utils.py` again |
| Error mentioning `torch.load` / torch version | `python -m pip install --upgrade "torch>=2.6"` |
| Port 8501 already in use | `python -m streamlit run app.py --server.port 8502` |
| Very first prediction is slow | Normal: the model loads once, then predictions take a fraction of a second on CPU |
| Result looks wrong | Check the confidence and warnings; use a sharp, single-leaf, daylight photo of a supported crop |

## 8. Verified vs. still to test

See the status table in the project hand-over notes (or the message that delivered this project). In short: parsing, lookup, image validation and quality checks have automated tests (`python selftest.py`); the real model download and real-image accuracy must be confirmed on your own machine.

## 9. Future enhancements (not required)

Fine-tune on your own field photos; Grad-CAM heat-maps; calibrated confidence and a "not a leaf" detector; independent field-photo evaluation; ONNX/TFLite export.

## 10. Credits

- Model: `linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification` (Hugging Face)
- Base: `google/mobilenet_v2_1.0_224`
- Data: PlantVillage — Hughes & Salathé (2015), arXiv:1511.08060
