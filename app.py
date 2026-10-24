import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image, UnidentifiedImageError
from predict import predict_image, ModelLoadError
from disease_information import get_guidance, format_label
from model_utils import CLASS_NAMES, REPO_ID, load_model
from gradcam import generate_gradcam

st.set_page_config(page_title="AgroVision AI", page_icon="🌿", layout="wide")

st.markdown("""
<style>
:root { color-scheme: light; }
.stApp { background: #f4f8f4; color: #172b21 !important; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], section.main,
[data-testid="stVerticalBlock"] { color: #172b21; }
[data-testid="stMain"] p, [data-testid="stMain"] li,
[data-testid="stMain"] label, [data-testid="stMain"] span,
[data-testid="stMain"] div[data-testid="stMarkdownContainer"] { color: #20372a; }
[data-testid="stMain"] h1, [data-testid="stMain"] h2,
[data-testid="stMain"] h3, [data-testid="stMain"] h4 { color: #123b2a !important; }
[data-testid="stSidebar"] { background: #123b2a; }
[data-testid="stSidebar"] * { color: #f0fdf4 !important; }
.hero { padding: 1.6rem 1.8rem; border-radius: 18px; color: #ffffff !important;
background: linear-gradient(115deg,#123b2a,#28784b); margin-bottom: 1rem; }
.hero h1 { color: #ffffff !important; margin: 0; font-size: 2.2rem; }
.hero p { color: #f0fdf4 !important; margin: .45rem 0 0; }
.panel { background: #ffffff; color: #172b21; border: 1px solid #bbf7d0; padding: 1rem; border-radius: 14px; }
.note { color: #365846 !important; font-size: .92rem; }
[data-testid="stAlert"] p, [data-testid="stAlert"] div { color: #172b21 !important; }
[data-testid="stDataFrame"] *, [data-testid="stTable"] * { color: #172b21; }
.stButton button { font-weight: 700; }
</style>
""", unsafe_allow_html=True)

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.title("🌱 AgroVision AI")
    st.caption("AI-assisted crop disease screening")
    page = st.radio("Navigation", ["Disease Scanner", "Model & Metrics", "Dataset Explorer", "Methodology"])
    st.divider()
    st.caption("Local inference after the model files are cached.")
    st.caption("First prediction needs internet to download model files.")

if page == "Disease Scanner":
    hero("Crop Disease Scanner", "Upload a leaf photograph for an AI-assisted screening result.")
    left, right = st.columns([0.9, 1.1], gap="large")
    with left:
        st.subheader("1 · Upload a leaf photo")
        upload = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
        st.info("For best results, use a sharp photo of one leaf in good natural light.")
        analyse = st.button("🔍 Analyse leaf", type="primary", disabled=upload is None, use_container_width=True)
        st.caption("Supported input: JPG, JPEG and PNG. Images are processed by this local app.")
    image = None
    with right:
        st.subheader("2 · AI screening")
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
            except ModelLoadError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.caption("If this continues, share the full terminal error so we can diagnose it.")
    result = st.session_state.get("last_result")
    if result:
        st.divider()
        st.subheader("Prediction report")
        label = result["label"]
        confidence = float(result["confidence"])
        guidance = get_guidance(label)
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted class", format_label(label))
        c2.metric("Model score", f"{confidence * 100:.1f}%")
        c3.metric("Result status", "Review carefully" if confidence < .55 else "Screening result")
        st.progress(min(max(confidence, 0.0), 1.0), text="Softmax score; not a calibrated probability")
        if confidence < .55:
            st.warning("Low model score. Try another clear image and ask a local agricultural expert to assess the plant.")
        st.markdown("#### Top 3 model predictions")
        top_df = pd.DataFrame(result.get("top3", []))
        if not top_df.empty:
            top_df["Crop / class"] = top_df["label"].map(format_label)
            top_df["Score (%)"] = (top_df["score"].astype(float) * 100).round(2)
            fig = px.bar(top_df, x="Score (%)", y="Crop / class", orientation="h", text="Score (%)",
                         color_discrete_sequence=["#28784b"])
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=280,
                              margin=dict(l=5, r=15, t=15, b=5))
            st.plotly_chart(fig, use_container_width=True)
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
                            class_index = CLASS_NAMES.index(label)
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
        if len(result.get("top3", [])) > 1:
            runner_up = result["top3"][1]
            st.write(
                f"The next-ranked class is **{format_label(runner_up['label'])}** "
                f"({float(runner_up['score']) * 100:.1f}%). Comparing the top results can help show "
                "when the model is uncertain, but it does not replace expert confirmation."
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
            st.write("Model repository:", REPO_ID)
elif page == "Model & Metrics":
    hero("Model & Metrics", "Clear separation between publisher-reported results and this project's own testing.")
    st.subheader("Model used for inference")
    st.write("**Khawajaa/plant-disease-detector** — a published PyTorch EfficientNet-B4 classifier with 38 PlantVillage-style classes.")
    st.markdown("[Open the model card](https://huggingface.co/Khawajaa/plant-disease-detector)")
    st.caption("The model weights and publisher architecture are downloaded on first use and cached locally.")
    st.subheader("Publisher-reported metrics")
    st.warning("The following figures are copied from the model card, not measured by this app. Check the source model card for its current evaluation details.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Top-1 accuracy", "98.68%")
    m2.metric("Balanced accuracy", "98.75%")
    m3.metric("Macro F1", "0.9864")
    m4.metric("Top-5 accuracy", "99.99%")
    st.info("Project-specific accuracy, precision, recall, F1 and field-photo performance: NOT YET MEASURED.")
    st.markdown("#### Important model limitation")
    st.write("This model recognises only the 38 classes listed in its configured label list. Adding mango, rice, wheat, cotton, chilli or other crops to the dashboard does not make the current model capable of classifying their diseases. Those crops require a suitable model trained and evaluated for those classes.")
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
        ("03 · Inference", "A published EfficientNet-B4 checkpoint produces scores for 38 configured classes."),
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
