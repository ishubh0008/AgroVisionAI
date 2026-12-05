import streamlit as st
import pandas as pd
import json
import sqlite3
from datetime import datetime
from pathlib import Path
import plotly.express as px
from PIL import Image, UnidentifiedImageError
from predict import predict_image, ModelLoadError
from disease_information import get_guidance, format_label
from model_utils import CLASS_NAMES, load_model
from gradcam import generate_gradcam

st.set_page_config(page_title="AgroVision AI", page_icon="🌿", layout="wide")

st.markdown("""
<style>
:root { color-scheme: light; }
.stApp { background: linear-gradient(135deg, #f3f8f2 0%, #edf5ed 55%, #f8faf7 100%); color: #172b21 !important; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], section.main,
[data-testid="stVerticalBlock"] { color: #172b21; }
[data-testid="stMain"] p, [data-testid="stMain"] li,
[data-testid="stMain"] label, [data-testid="stMain"] span,
[data-testid="stMain"] div[data-testid="stMarkdownContainer"] { color: #20372a; }
[data-testid="stMain"] h1, [data-testid="stMain"] h2,
[data-testid="stMain"] h3, [data-testid="stMain"] h4 { color: #123b2a !important; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#102f23 0%,#17633b 100%); }
[data-testid="stSidebar"] * { color: #f0fdf4 !important; }
.hero { padding: 2rem 2.1rem; border-radius: 22px; color: #ffffff !important;
background: radial-gradient(circle at 85% 15%, rgba(164,230,53,.28), transparent 28%),
linear-gradient(115deg,#102f23 0%,#17633b 58%,#27804c 100%);
margin: .2rem 0 1.35rem; box-shadow: 0 12px 28px rgba(16,47,35,.16); border: 1px solid rgba(255,255,255,.16); }
[data-testid="stMain"] .hero h1, .hero h1 { color: #ffffff !important; margin: 0; font-size: 2.35rem; line-height: 1.18; letter-spacing: -.035em; font-weight: 800; }
[data-testid="stMain"] .hero p, .hero p { color: #effff3 !important; margin: .7rem 0 0; font-size: 1.05rem; line-height: 1.55; }
.panel { background: rgba(255,255,255,.92); color: #172b21; border: 1px solid #d4e7d6; padding: 1.15rem; border-radius: 18px; box-shadow: 0 5px 18px rgba(25,70,42,.055); }
.note { color: #365846 !important; font-size: .92rem; }
[data-testid="stAlert"] p, [data-testid="stAlert"] div { color: #172b21 !important; }
[data-testid="stDataFrame"] *, [data-testid="stTable"] * { color: #172b21; }
[data-testid="stFileUploader"] { background: rgba(255,255,255,.78); border: 1px dashed #8eb99b; border-radius: 16px; padding: .5rem; }
.stButton button { font-weight: 700; border-radius: 12px; min-height: 2.8rem; transition: all .15s ease; }
.stButton button[kind="primary"] { background: linear-gradient(100deg,#17633b,#27804c); border: 0; color: white; box-shadow: 0 5px 14px rgba(23,99,59,.16); }
.stButton button[kind="primary"]:hover { background: #104b2e; border: 0; color: white; transform: translateY(-1px); }
[data-testid="stMetric"] { background: rgba(255,255,255,.82); border: 1px solid #d8e9d8; border-radius: 16px; padding: .9rem 1rem; box-shadow: 0 4px 14px rgba(25,70,42,.04); }
hr { border-color: #d7e7d8; }
</style>
""", unsafe_allow_html=True)

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


# Local SQLite database: scan history remains on this computer.
DB_PATH = Path(__file__).resolve().parent / "agrovision_history.db"

def init_history_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                top3_json TEXT NOT NULL
            )
        """)

def save_scan_history(filename, result):
    init_history_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO scans (scanned_at, filename, predicted_class, confidence, top3_json) VALUES (?, ?, ?, ?, ?)",
            (
                datetime.now().astimezone().isoformat(timespec="seconds"),
                str(filename or "uploaded image"),
                str(result["label"]),
                float(result["confidence"]),
                json.dumps(result.get("top3", [])),
            ),
        )

def read_scan_history():
    init_history_db()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            "SELECT id, scanned_at, filename, predicted_class, confidence, top3_json FROM scans ORDER BY id DESC",
            conn,
        )

with st.sidebar:
    st.title("🌱 AgroVision AI")
    st.caption("AI-assisted crop disease screening")
    page = st.radio("Navigation", ["Disease Scanner", "Prediction History", "Model & Metrics", "Dataset Explorer", "Methodology"])
    st.divider()
    st.caption("Local inference after the model files are cached.")
    st.caption("Predictions use your locally saved Version 2 model.")

if page == "Disease Scanner":
    hero("🌿 Crop Disease Scanner", "A smarter first look at leaf health. Upload a clear image to explore the model's prediction.")
    stat1, stat2, stat3 = st.columns(3)
    stat1.markdown("**🧠 AI screening**  \n<small>38 trained label classes</small>", unsafe_allow_html=True)
    stat2.markdown("**💻 Local inference**  \n<small>Runs on your computer</small>", unsafe_allow_html=True)
    stat3.markdown("**🔎 Explainable results**  \n<small>Top predictions + Grad-CAM</small>", unsafe_allow_html=True)
    st.markdown("---")
    left, right = st.columns([0.95, 1.05], gap="large")
    with left:
        st.subheader("①  Upload your leaf")
        upload = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
        st.markdown('<div class="panel"><strong>📸 Photo tips</strong><br><span style="color:#365846">Use one in-focus leaf, natural daylight, and a simple background. Keep the whole leaf visible.</span></div>', unsafe_allow_html=True)
        analyse = st.button("🔍 Analyse leaf", type="primary", disabled=upload is None, use_container_width=True)
        st.caption("JPG / JPEG / PNG · Images are processed by this local app.")
    image = None
    with right:
        st.subheader("②  Preview & screen")
        if upload is not None:
            try:
                image = Image.open(upload).convert("RGB")
                st.image(image, caption="Uploaded leaf image", use_container_width=True)
            except (UnidentifiedImageError, OSError, ValueError):
                st.error("This file could not be read as an image. Please choose a valid JPG or PNG.")
    if analyse and image is not None:
        with st.spinner("Loading model and analysing image. The first run may take several minutes..."):
            try:
                st.session_state["last_result"] = predict_image(image)
                st.session_state["last_image"] = image.copy()
                st.session_state["last_filename"] = upload.name if upload else "uploaded image"
                save_scan_history(st.session_state["last_filename"], st.session_state["last_result"])
            except ModelLoadError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.caption("If this continues, share the full terminal error so we can diagnose it.")
    result = st.session_state.get("last_result")
    if result:
        st.divider()
        st.subheader("Prediction report")
        st.info(
            "Model limitation: AgroVision AI currently supports 38 trained "
            "PlantVillage classes. If the uploaded plant is outside these "
            "classes, the prediction may be incorrect. Please verify the "
            "crop and disease before relying on the result."
   )
        label = result["label"]
        confidence = float(result["confidence"])
        guidance = get_guidance(label)
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted class", format_label(label))
        c2.metric("Model score", f"{confidence * 100:.1f}%")
        c3.metric("Result status","Uncertain — verify" if confidence < 0.55 else "Model suggestion")
        st.progress(min(max(confidence, 0.0), 1.0), text="Softmax score; not a calibrated probability")
        if confidence < .55:
            st.warning("Low model score. Try another clear image and ask a local agricultural expert to assess the plant.")
        
        st.markdown("#### AI explanation")
        st.write(
            f"The classifier ranked **{format_label(label)}** first among its 38 known classes "
            f"with a softmax score of **{confidence * 100:.1f}%**. This is a relative model score, "
            "not a calibrated probability that the diagnosis is correct."
        )
        with st.expander("🔬 Generate Grad-CAM visual explanation", expanded=False):
            st.write(
                "Grad-CAM highlights image regions that influence the selected class score. "
                "It is not a disease segmentation mask and does not prove highlighted tissue is infected."
            )
            opacity = st.slider("Heatmap overlay opacity", min_value=0.10, max_value=0.85,
                                value=0.45, step=0.05, key="scanner_gradcam_opacity")
            if st.button("Generate Grad-CAM", key="scanner_generate_gradcam", type="primary"):
                source_image = st.session_state.get("last_image")
                if source_image is None:
                    st.error("Please analyse a leaf image first.")
                else:
                    with st.spinner("Computing Grad-CAM gradients for the predicted class..."):
                        try:
                            model = load_model()
                            class_index = model.agrovision_class_names.index(label)

                            heatmap, overlay, target_layer = generate_gradcam(
                            model, source_image, class_index, opacity=opacity
)
                            st.session_state["last_gradcam"] = {
                                "heatmap": heatmap, "overlay": overlay,
                                "target_layer": target_layer, "label": label,
                            }
                        except Exception as exc:
                            st.error(f"Grad-CAM failed: {exc}")
                            st.caption(
                                "If you recently updated model_utils.py, stop Streamlit with Ctrl+C "
                                "and restart it so the model is rebuilt outside inference mode."
                            )
            cam_result = st.session_state.get("last_gradcam")
            if cam_result and cam_result.get("label") == label:
                cam1, cam2 = st.columns(2)
                cam1.image(cam_result["heatmap"], caption="Grad-CAM heatmap", use_container_width=True)
                cam2.image(cam_result["overlay"], caption="Heatmap over original leaf", use_container_width=True)
                st.caption(f"Target layer: {cam_result['target_layer']}")
                from io import BytesIO
                buf = BytesIO()
                cam_result["overlay"].save(buf, format="PNG")
                st.download_button(
                    "Download Grad-CAM overlay (PNG)", data=buf.getvalue(),
                    file_name="agrovision_gradcam_overlay.png", mime="image/png",
                    key="download_scanner_gradcam"
                )
        
        st.markdown("#### What the result may mean")
        st.write(guidance["summary"])
        st.markdown("#### Crop-specific cautious next steps")
        for item in guidance["steps"]:
            st.markdown(f"- {item}")
        st.warning("This is an educational screening tool, not a definitive diagnosis. Similar symptoms can have different causes. Confirm with a local agricultural extension officer before treatment; do not choose pesticides from this prediction alone.")
        with st.expander("Technical details"):
            st.write("Image file:", st.session_state.get("last_filename", "uploaded image"))
            st.write("Raw class label:", label)
            st.write("Model architecture: MobileNetV3-Small")
            st.write("Checkpoint: models/agrovision_mobilenetv3_v2/best_model.pth")
elif page == "Prediction History":
    hero("Prediction History", "Review previous leaf scans saved locally on this computer.")
    history_df = read_scan_history()
    if history_df.empty:
        st.info("No scans saved yet. Open Disease Scanner, upload a leaf image, and click Analyse leaf. Each successful prediction will appear here.")
    else:
        total_scans = len(history_df)
        mean_score = float(history_df["confidence"].mean()) * 100
        latest_time = history_df.iloc[0]["scanned_at"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Total scans", f"{total_scans:,}")
        m2.metric("Average model score", f"{mean_score:.1f}%")
        m3.metric("Latest scan", str(latest_time).replace("T", " ")[:16])
        st.markdown("### Saved scans")
        display_df = history_df[["id", "scanned_at", "filename", "predicted_class", "confidence"]].copy()
        display_df["scanned_at"] = display_df["scanned_at"].str.replace("T", " ", regex=False)
        display_df["predicted_class"] = display_df["predicted_class"].map(format_label)
        display_df["confidence"] = (display_df["confidence"] * 100).round(2)
        display_df = display_df.rename(columns={
            "id": "Scan ID", "scanned_at": "Date & time", "filename": "Image filename",
            "predicted_class": "Predicted class", "confidence": "Model score (%)"
        })
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        csv_data = display_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Download history as CSV", data=csv_data,
            file_name="agrovision_prediction_history.csv", mime="text/csv",
            key="download_prediction_history"
        )
        st.markdown("### Inspect a saved scan")
        scan_ids = history_df["id"].astype(int).tolist()
        selected_id = st.selectbox(
            "Choose a scan ID",
            options=scan_ids,
            format_func=lambda scan_id: (
                f"#{scan_id} · {history_df.loc[history_df['id'] == scan_id, 'filename'].iloc[0]} · "
                f"{format_label(history_df.loc[history_df['id'] == scan_id, 'predicted_class'].iloc[0])}"
            ),
        )
        selected = history_df.loc[history_df["id"] == selected_id].iloc[0]
        d1, d2 = st.columns(2)
        d1.metric("Predicted class", format_label(selected["predicted_class"]))
        d2.metric("Model score", f"{float(selected['confidence']) * 100:.2f}%")
        try:
            saved_top = json.loads(selected["top3_json"])
            if saved_top:
                top_saved_df = pd.DataFrame(saved_top)
                top_saved_df["Class"] = top_saved_df["label"].map(format_label)
                top_saved_df["Score (%)"] = (top_saved_df["score"].astype(float) * 100).round(2)
                st.dataframe(top_saved_df[["Class", "Score (%)"]], use_container_width=True, hide_index=True)
        except (ValueError, TypeError, KeyError):
            st.caption("Top prediction details are unavailable for this scan.")
        st.caption("History stores scan metadata and top predictions, not the uploaded image. The database is local to this project folder.")
        with st.expander("Delete all saved history"):
            st.warning("This permanently deletes the saved scan records from this computer.")
            if st.button("Delete all history", type="secondary", key="delete_all_history"):
                with sqlite3.connect(DB_PATH) as conn:
                    conn.execute("DELETE FROM scans")
                st.success("Prediction history cleared.")
                st.rerun()

elif page == "Model & Metrics":
    hero("Model Performance Centre", "Evaluation results from your own AgroVision AI training run.")

    # Load the saved Version 2 metrics.
    project_dir = Path(__file__).resolve().parent
    metrics_candidates = [
    project_dir / "models" / "agrovision_mobilenetv3_v2" / "metrics.json",
    ]
    metrics_path = next((path for path in metrics_candidates if path.is_file()), None)

    if metrics_path is None:
       st.error("Could not find Version 2 metrics.json.")
       st.code("models/agrovision_mobilenetv3_v2/metrics.json")
    else:
        try:
            with metrics_path.open("r", encoding="utf-8") as file:
                project_metrics = json.load(file)

            st.success(f"Loaded saved evaluation results: {metrics_path.relative_to(project_dir)}")
            st.subheader("Your trained model · held-out test results")
            st.caption(
                "These figures are read from your training script's metrics.json. "
                "They describe the locally trained MobileNetV3-Small model and its saved test evaluation."
            )

            test_accuracy = float(project_metrics["test_accuracy"])
            test_macro_f1 = float(project_metrics["test_macro_f1"])
            test_loss = float(project_metrics["test_loss"])
            test_images = int(project_metrics["test_images"])

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Test accuracy", f"{test_accuracy * 100:.2f}%")
            k2.metric("Test macro F1", f"{test_macro_f1:.4f}")
            k3.metric("Test loss", f"{test_loss:.4f}")
            k4.metric("Held-out test images", f"{test_images:,}")

            st.markdown("#### Dataset and training summary")
            train_count = int(project_metrics.get("training_images", 0))
            val_count = int(project_metrics.get("validation_images", 0))
            epochs_count = int(project_metrics.get("epochs", len(project_metrics.get("history", []))))
            elapsed = float(project_metrics.get("elapsed_seconds", 0))
            duration_minutes = elapsed / 60
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Training images", f"{train_count:,}")
            s2.metric("Validation images", f"{val_count:,}")
            s3.metric("Training epochs", str(epochs_count))
            s4.metric("Training time", f"{duration_minutes:.1f} min" if elapsed else "Not recorded")

            info_left, info_right = st.columns(2)
            with info_left:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown("**Training configuration**")
                st.write(f"Architecture: {project_metrics.get('architecture', 'Not recorded')}")
                st.write(f"Dataset: {project_metrics.get('dataset', 'Not recorded')}")
                st.write(f"Image size: {project_metrics.get('image_size', 'Not recorded')} × {project_metrics.get('image_size', 'Not recorded')}")
                st.write(f"Batch size: {project_metrics.get('batch_size', 'Not recorded')}")
                st.write(f"Random seed: {project_metrics.get('seed', 'Not recorded')}")
                st.markdown('</div>', unsafe_allow_html=True)
            with info_right:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown("**Evaluation notes**")
                st.write(f"Configured classes: {len(project_metrics.get('class_names', []))}")
                st.write("Test metrics are from the saved held-out test evaluation.")
                st.write("Validation curves below are tracked across training epochs.")
                st.markdown('</div>', unsafe_allow_html=True)

            history = project_metrics.get("history", [])
            if history:
                st.markdown("#### Training progress by epoch")
                history_df = pd.DataFrame(history)
                if "epoch" in history_df.columns:
                    history_df["epoch"] = pd.to_numeric(history_df["epoch"], errors="coerce")
                    chart_col1, chart_col2 = st.columns(2)
                    if {"epoch", "train_loss", "val_loss"}.issubset(history_df.columns):
                        loss_df = history_df.melt(
                            id_vars="epoch", value_vars=["train_loss", "val_loss"],
                            var_name="Loss type", value_name="Loss"
                        )
                        loss_fig = px.line(
                            loss_df, x="epoch", y="Loss", color="Loss type", markers=True,
                            title="Training vs validation loss",
                            color_discrete_sequence=["#28784b", "#e5a000"]
                        )
                        loss_fig.update_layout(height=330, margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
                        chart_col1.plotly_chart(loss_fig, use_container_width=True)
                    if {"epoch", "val_accuracy", "val_macro_f1"}.issubset(history_df.columns):
                        score_df = history_df.melt(
                            id_vars="epoch", value_vars=["val_accuracy", "val_macro_f1"],
                            var_name="Metric", value_name="Score"
                        )
                        score_df["Score (%)"] = score_df["Score"] * 100
                        score_fig = px.line(
                            score_df, x="epoch", y="Score (%)", color="Metric", markers=True,
                            title="Validation accuracy vs macro F1",
                            color_discrete_sequence=["#28784b", "#3182ce"]
                        )
                        score_fig.update_layout(height=330, margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
                        chart_col2.plotly_chart(score_fig, use_container_width=True)
                st.dataframe(history_df, use_container_width=True, hide_index=True)

            st.markdown("#### Detailed evaluation artifacts")
            report_path = project_dir / "models" / "agrovision_mobilenetv3_v2" / "classification_report.txt"
            matrix_path = project_dir / "models" / "agrovision_mobilenetv3_v2" / "confusion_matrix.png"
            if report_path.is_file():
                with st.expander("View per-class precision, recall and F1 report"):
                    st.text(report_path.read_text(encoding="utf-8", errors="replace"))
                    st.download_button(
                        "Download classification report",
                        data=report_path.read_bytes(),
                        file_name="classification_report.txt",
                        mime="text/plain"
                    )
            else:
                st.info("Per-class report not found beside metrics.json yet. The overall test metrics above are available.")
            if matrix_path.is_file():
                st.image(str(matrix_path), caption="Confusion matrix saved by the training run", use_container_width=True)
            else:
                st.info("Confusion matrix image not found at models/agrovision_mobilenetv3/confusion_matrix.png.")

            st.markdown("#### Model currently used by the scanner")
            st.success(
                "The scanner uses your locally trained MobileNetV3-Small Version 2 checkpoint. "
                "The evaluation metrics displayed above belong to this model's held-out test evaluation."
     )
            st.caption(
                "Evaluation metrics are meaningful only for the stated model and test split. "
                "Performance on real farm photographs has not been established by these dataset scores."
            )
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            st.error(f"Could not read the saved evaluation metrics: {exc}")
            st.caption("Check that metrics.json is valid JSON and was produced by the training script.")
elif page == "Dataset Explorer":
    hero("Dataset Explorer", "Inspect the classes supported by the currently configured model.")
    parsed = []
    for name in CLASS_NAMES:
        crop, disease = name.split("___", 1)
        parsed.append({"Crop class": crop.replace("_", " "), "Disease / state": disease.replace("_", " ").strip()})
    df = pd.DataFrame(parsed)
    crop_options = ["All crops"] + sorted(df["Crop class"].unique().tolist())
    selected = st.selectbox("Filter by crop", crop_options)
    filtered = df if selected == "All crops" else df[df["Crop class"] == selected]
    a, b = st.columns(2)
    a.metric("Configured model classes", len(CLASS_NAMES))
    b.metric("Crop groups", df["Crop class"].nunique())
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.subheader("Model class coverage by crop")
    coverage = df.groupby("Crop class", as_index=False).size().rename(columns={"size": "Configured classes"})
    coverage = coverage.sort_values("Configured classes", ascending=True)
    coverage_fig = px.bar(
        coverage, x="Configured classes", y="Crop class", orientation="h",
        text="Configured classes", color_discrete_sequence=["#28784b"],
        title="Number of supported labels per crop"
    )
    coverage_fig.update_layout(height=max(350, 24 * len(coverage)), margin=dict(l=5, r=10, t=45, b=5))
    st.plotly_chart(coverage_fig, use_container_width=True)
    st.caption("This graph counts configured model labels per crop. It is NOT the number of dataset images and does not measure model accuracy.")
    st.caption("This table is generated from model_utils.py's CLASS_NAMES. It is not a copy of the full training dataset.")
    st.markdown("[Model and dataset reference](https://huggingface.co/Khawajaa/plant-disease-detector)")
    st.warning("Current model coverage does not include every crop requested for AgroVision AI. Mango, rice, wheat, cotton, chilli and banana disease classification are not supported by this 38-class model.")
elif page == "Methodology":
    hero("Project Methodology", "From image upload to ranked model output and cautious guidance.")
    steps = [
        ("01 · Upload", "User selects a JPG, JPEG or PNG leaf photograph."),
        ("02 · Validate and preprocess", "Pillow converts the image to RGB; the model transform resizes, center-crops and normalises it."),
        ("03 · Inference", "The locally trained MobileNetV3-Small Version 2 model produces scores for 38 configured classes."),
        ("04 · Ranked predictions", "The app shows the leading class, its softmax score and up to three ranked classes."),
        ("05 · Advice layer", "The disease guidance module maps the predicted class to general prevention and confirmation steps."),
        ("06 · Human confirmation", "The app clearly states that model output is not a definitive diagnosis.")
    ]
    for title, desc in steps:
        st.markdown(f"**{title}**  \n{desc}")
    st.subheader("How to interpret the AI explanation")
    st.markdown(
        "- **Predicted class:** the model's highest-ranked label from its configured classes.\n"
        "- **Score:** a relative softmax score, not a calibrated chance that the diagnosis is correct.\n"
        "- **Top 3:** the three highest-scoring labels, useful for reviewing ambiguity.\n"
        "- **Visual explanation:** this version does not include Grad-CAM or a leaf heatmap; do not assume it has identified a particular spot."
    )
    st.subheader("Known limitations")
    st.markdown(
        "- The classifier is closed-set and may rank an unrelated image as one of its known classes.\n"
        "- Softmax scores are not guaranteed calibrated probabilities.\n"
        "- The app has not measured performance on real farm photos.\n"
        "- The current model supports 38 classes, not all requested crops.\n"
        "- Treatment and pesticide decisions must be confirmed by a qualified local agricultural expert."
    )
st.caption("AgroVision AI · Educational prototype · CPU inference supported")
