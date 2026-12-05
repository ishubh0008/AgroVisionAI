"""
AgroVision AI - Crop Disease Detection System
Run with:  python -m streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html as html_lib
import inspect
import re
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import predict as predict_mod
from disease_information import GENERAL_NEXT_STEPS, get_disease_info
from model_utils import (
    LOCAL_DATASET_DIR, MODEL_CARD_REPORTED, MODEL_DIR, MODEL_PAGE_URL,
    MODEL_REPO_ID, MODEL_REVISION, ModelDownloadError, ModelLoadError,
    ModelNotFoundError, check_model_files, download_model, load_evaluation_results,
    load_model, model_is_available, parse_label, read_id2label,
)
from predict import InvalidImageError, load_image, predict_image

st.set_page_config(page_title="AgroVision AI", page_icon="🌿", layout="wide",
                   initial_sidebar_state="expanded")


# --------------------------------------------------------------------------- #
# Small compatibility helpers (Streamlit renamed use_container_width -> width)
# --------------------------------------------------------------------------- #
def _st_version() -> tuple:
    try:
        return tuple(int(p) for p in st.__version__.split(".")[:2])
    except ValueError:
        return (0, 0)


_STRETCH = {"width": "stretch"} if _st_version() >= (1, 49) else {"use_container_width": True}


def show_df(df) -> None:
    st.dataframe(df, hide_index=True, **_STRETCH)


def show_img(img, caption: str) -> None:
    st.image(img, caption=caption, **_STRETCH)


def show_plot(fig, key: str) -> None:
    if "width" in inspect.signature(st.plotly_chart).parameters:
        st.plotly_chart(fig, width="stretch", key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key)


GREENS = ["#1B4332", "#2D6A4F", "#40916C", "#74C69D", "#B7E4C7"]
DISCLAIMER = ("AgroVision AI is a college-project prototype. Its predictions are "
              "<b>not a definitive agricultural diagnosis</b>. Always confirm with a "
              "qualified local agricultural expert before taking any action.")

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
CSS = """
<style>
html, body, [class*="css"] { font-family: 'Segoe UI', system-ui, -apple-system, Roboto, Arial, sans-serif; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1250px; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0F2D20 0%, #1B4332 55%, #2D6A4F 100%); }
[data-testid="stSidebar"] * { color: #EAF7EF !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.18); }
.brand { display:flex; align-items:center; gap:.6rem; margin-bottom:.2rem; }
.brand .logo { font-size:2rem; }
.brand .name { font-size:1.35rem; font-weight:800; letter-spacing:.3px; }
.brand-sub { font-size:.78rem; opacity:.8; margin-bottom:.8rem; }
.hero { background: linear-gradient(120deg, #1B4332 0%, #2D6A4F 55%, #40916C 100%);
  border-radius: 20px; padding: 2rem 2.2rem; color: #fff; margin-bottom: 1.2rem;
  box-shadow: 0 10px 30px rgba(27,67,50,.25); position: relative; overflow: hidden; }
.hero:after { content:"🌱"; position:absolute; right:1.6rem; top:.4rem; font-size:6.5rem; opacity:.15; }
.hero h1 { color:#fff; margin:0 0 .3rem 0; font-size:2rem; font-weight:800; }
.hero p { color:#D8F3DC; margin:0; font-size:1rem; max-width:760px; }
.disclaimer { background:#FFF8E6; border:1px solid #F2D58A; border-left:6px solid #E0A800;
  border-radius:12px; padding:.8rem 1rem; color:#5B4500; font-size:.92rem; margin-bottom:1rem; }
.card { background:#fff; border:1px solid #DCEBE2; border-radius:16px; padding:1.2rem 1.3rem;
  box-shadow:0 4px 14px rgba(27,67,50,.07); margin-bottom:1rem; }
.card h3 { margin-top:0; color:#1B4332; }
.kpi { background:#fff; border:1px solid #DCEBE2; border-radius:16px; padding:1rem 1.2rem;
  box-shadow:0 4px 14px rgba(27,67,50,.07); }
.kpi .label { font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; color:#52796F; }
.kpi .value { font-size:1.7rem; font-weight:800; color:#1B4332; }
.kpi .note { font-size:.78rem; color:#6B8279; }
.result-crop { font-size:.85rem; text-transform:uppercase; letter-spacing:.08em; color:#52796F; font-weight:700; }
.result-name { font-size:1.9rem; font-weight:800; color:#1B4332; line-height:1.2; margin:.1rem 0 .6rem 0; }
.badge { display:inline-block; padding:.2rem .7rem; border-radius:999px; font-size:.8rem; font-weight:700; }
.badge.high { background:#D8F3DC; color:#1B4332; }
.badge.moderate { background:#FFF1C9; color:#7A5800; }
.badge.low { background:#FFD9D6; color:#8A1C14; }
.badge.neutral { background:#E3EEE8; color:#2D6A4F; }
.bar-wrap { background:#E3EEE8; border-radius:999px; height:14px; overflow:hidden; margin:.4rem 0 .2rem 0; }
.bar-fill { height:14px; border-radius:999px; background:linear-gradient(90deg,#40916C,#1B4332); }
.not-measured { background:#F1F4F2; border:1px dashed #A9B8B0; border-radius:12px; padding:.7rem 1rem; color:#53645B; }
.step { background:#fff; border:1px solid #DCEBE2; border-radius:14px; padding:.9rem 1rem; height:100%; }
.step .n { display:inline-block; width:1.7rem; height:1.7rem; line-height:1.7rem; text-align:center;
  background:#2D6A4F; color:#fff; border-radius:50%; font-weight:700; margin-bottom:.4rem; }
div.stButton > button { background:#2D6A4F; color:#fff; border:0; border-radius:10px; padding:.55rem 1.2rem; font-weight:600; }
div.stButton > button:hover { background:#1B4332; color:#fff; }
[data-testid="stFileUploader"] section { border:2px dashed #74C69D; border-radius:16px; background:#FBFEFC; }
.stTabs [data-baseweb="tab"] { font-weight:600; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(s: str) -> None:
    """Render HTML (strips leading spaces so Markdown does not treat it as code)."""
    st.markdown(re.sub(r"\n\s+", "\n", s.strip()), unsafe_allow_html=True)


def esc(x) -> str:
    return html_lib.escape(str(x))


def hero(title: str, subtitle: str) -> None:
    html(f'<div class="hero"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>')


def disclaimer() -> None:
    html(f'<div class="disclaimer">⚠️ {DISCLAIMER}</div>')


def kpi(label: str, value: str, note: str = "") -> str:
    return (f'<div class="kpi"><div class="label">{esc(label)}</div>'
            f'<div class="value">{esc(value)}</div><div class="note">{esc(note)}</div></div>')


def style_fig(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family="Segoe UI, Arial", color="#1B2A22"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


# --------------------------------------------------------------------------- #
# Model loading (cached) and first-run setup
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the plant-disease model...")
def get_model():
    return load_model()


def setup_panel() -> None:
    ok, missing = check_model_files()
    st.error("The pretrained model has not been downloaded yet, so predictions are disabled.")
    html(f"""
    <div class="card"><h3>One-time model download</h3>
    <ul>
    <li><b>Model:</b> {esc(MODEL_REPO_ID)} (MobileNetV2, 38 classes)</li>
    <li><b>Needs:</b> internet once, plus a small amount of disk space (expected to be
    tens of MB; check the Files tab on Hugging Face for the exact size).</li>
    <li><b>Saved to:</b> <code>{esc(MODEL_DIR)}</code></li>
    <li><b>Missing right now:</b> {esc(', '.join(missing))}</li>
    <li>After the download, the app works fully offline.</li>
    </ul></div>""")
    if st.button("⬇️ Download model now"):
        with st.spinner("Downloading model files..."):
            try:
                download_model()
            except ModelDownloadError as exc:
                st.error(str(exc))
                return
        st.success("Download complete. Loading...")
        st.cache_resource.clear()
        st.rerun()
    st.caption("Alternative: stop the app and run  python model_utils.py  in the terminal.")


def get_loaded_or_none():
    """Return (LoadedModel | None, error_message | None)."""
    if not model_is_available():
        return None, "missing"
    try:
        return get_model(), None
    except (ModelNotFoundError, ModelLoadError) as exc:
        return None, str(exc)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_diagnose(loaded) -> None:
    hero("Crop Disease Detection",
         "Upload a close-up photo of a single plant leaf. A pretrained deep-learning model "
         "running on your own computer will suggest the most likely crop and condition.")
    disclaimer()

    if loaded is None:
        return

    uploaded = st.file_uploader("Upload a leaf photograph (JPG, PNG, WEBP or BMP)",
                                type=["jpg", "jpeg", "png", "webp", "bmp"])
    if uploaded is None:
        html("""<div class="card"><h3>Tips for a good photo</h3>
        <ul><li>Photograph <b>one leaf</b>, filling most of the frame, in daylight.</li>
        <li>Keep it sharp (no blur) and avoid strong glare or shadows.</li>
        <li>The model was trained on the 14 crops of the PlantVillage dataset, mostly on plain
        backgrounds, so photos of other plants or busy field scenes may give poor results.</li></ul></div>""")
        show_history()
        return

    data = uploaded.getvalue()
    try:
        img = load_image(data)
    except InvalidImageError as exc:
        st.error(f"❌ {exc}")
        return

    file_key = hashlib.md5(data).hexdigest()
    with st.spinner("Analysing the leaf..."):
        try:
            result = predict_image(img, loaded)
        except Exception as exc:  # unexpected runtime problem: never crash the page
            st.error(f"Prediction failed: {exc}")
            return

    best = result.best
    info = get_disease_info(best.parsed.raw)
    log_history(file_key, uploaded.name, best, result)

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        show_img(img, f"{uploaded.name} ({img.width}x{img.height}px)")
        q = result.quality
        st.caption(f"Image checks - sharpness {q['blur_score']}, brightness {q['brightness']}, "
                   f"green area {q['green_fraction']:.0%}. (Simple heuristics only.)")

    with right:
        level = result.confidence_level
        level_text = {"high": "High confidence", "moderate": "Moderate confidence",
                      "low": "Low confidence - unreliable"}[level]
        status = "Healthy" if best.parsed.is_healthy else "Condition detected"
        pct = best.probability * 100
        label_prefix = "Possible (low confidence): " if level == "low" else ""
        html(f"""<div class="card">
        <div class="result-crop">{esc(best.parsed.crop)}</div>
        <div class="result-name">{esc(label_prefix)}{esc(best.parsed.condition)}</div>
        <span class="badge {level}">{level_text}</span>
        <span class="badge neutral">{status}</span>
        <div style="margin-top:.9rem;font-size:.85rem;color:#52796F;">Model confidence</div>
        <div class="bar-wrap"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>
        <div style="font-weight:700;color:#1B4332;">{pct:.1f}%
        <span style="font-weight:400;color:#6B8279;font-size:.8rem;">
        &nbsp;(softmax score, not a guaranteed probability of being correct)</span></div>
        <div style="font-size:.78rem;color:#6B8279;margin-top:.5rem;">Inference: {result.inference_ms:.0f} ms on CPU</div>
        </div>""")

        for w in result.warnings:
            (st.error if level == "low" and "Low confidence" in w else st.warning)(w)

        names = [f"{s.parsed.crop}: {s.parsed.condition}" for s in result.top]
        probs = [s.probability * 100 for s in result.top]
        fig = go.Figure(go.Bar(x=probs[::-1], y=names[::-1], orientation="h",
                               marker_color=GREENS[1:4][::-1],
                               text=[f"{p:.1f}%" for p in probs[::-1]], textposition="outside"))
        fig.update_xaxes(range=[0, 115], title="Confidence (%)")
        fig.update_layout(title="Top-3 predictions")
        show_plot(style_fig(fig, 260), "top3")

    st.markdown("### About this result")
    if level == "low":
        st.info("Because confidence is low, the notes below describe only the model's *best guess* and "
                "may not apply to your plant. Retake the photo or consult an expert first.")
    if not info.get("found"):
        st.info("No reference text exists for this class in the project library.")

    tab1, tab2, tab3 = st.tabs(["📋 Overview", "🛡️ Prevention", "🧭 Cautious next steps"])
    with tab1:
        st.markdown(f"**{info['name']}**  ·  *{info['category']}*")
        st.markdown(f"**Cause:** {info['cause']}")
        st.markdown(f"**What it can look like:** {info['symptoms']}")
        st.markdown(f"**Favoured by:** {info['favoured_by']}")
    with tab2:
        for item in info["prevention"]:
            st.markdown(f"- {item}")
    with tab3:
        for item in info["next_steps"]:
            st.markdown(f"- {item}")
        with st.expander("General cautious checklist"):
            for item in GENERAL_NEXT_STEPS:
                st.markdown(f"- {item}")
    disclaimer()
    show_history()


def log_history(file_key, name, best, result) -> None:
    hist = st.session_state.setdefault("history", [])
    if hist and hist[-1]["key"] == file_key:
        return
    hist.append({"key": file_key, "Time": datetime.now().strftime("%H:%M:%S"), "File": name,
                 "Crop": best.parsed.crop, "Condition": best.parsed.condition,
                 "Confidence %": round(best.probability * 100, 1),
                 "Level": result.confidence_level})


def show_history() -> None:
    hist = st.session_state.get("history", [])
    if not hist:
        return
    with st.expander(f"Session history ({len(hist)} analysed this session)"):
        df = pd.DataFrame(hist).drop(columns=["key"])
        show_df(df)
        fig = px.bar(df, x="File", y="Confidence %", color="Level",
                     color_discrete_map={"high": "#2D6A4F", "moderate": "#E0A800", "low": "#C0392B"})
        show_plot(style_fig(fig, 260), "hist_chart")


def page_performance(loaded) -> None:
    hero("Model Performance", "What is known - and what has not been measured - about this model.")
    disclaimer()

    c = st.columns(4)
    c[0].markdown(kpi("Reported accuracy", f"{MODEL_CARD_REPORTED['accuracy']:.2%}",
                      "Self-reported by model author"), unsafe_allow_html=True)
    c[1].markdown(kpi("Reported loss", f"{MODEL_CARD_REPORTED['cross_entropy_loss']:.2f}",
                      "Cross-entropy, self-reported"), unsafe_allow_html=True)
    c[2].markdown(kpi("Classes", str(len(loaded.id2label)) if loaded else "38", "From model config"),
                  unsafe_allow_html=True)
    c[3].markdown(kpi("Input size", "224 x 224", "RGB"), unsafe_allow_html=True)

    st.markdown("#### Source and caveats of the reported numbers")
    st.markdown(
        f"- Accuracy and loss come from the author's [model card]({MODEL_PAGE_URL}). "
        "**This project did not reproduce them.**\n"
        "- The card says 'evaluation set' in its text, but its metadata lists the split as 'train', "
        "so it is unclear whether the figure is a clean held-out score.\n"
        "- The dataset is lab-style PlantVillage imagery; accuracy on real field photos will likely be lower.\n"
        "- Overall accuracy hides weak classes; per-class results are not published on the card.")

    st.markdown("#### Metrics measured by this project")
    res = load_evaluation_results()
    if res is None:
        html("""<div class="not-measured"><b>Precision, recall, F1-score, per-class results and confusion
        matrix: NOT YET MEASURED.</b><br>No local evaluation has been run. If you place labelled images in
        <code>data/dataset/&lt;class_label&gt;/</code> and run <code>python evaluate_local.py</code>,
        real results will appear here automatically.</div>""")
        return

    st.success(f"Local evaluation found - measured {res['measured_at']} on {res['num_images']} images "
               f"from `{res['data_dir']}`.")
    st.warning("If these images come from PlantVillage, the model has probably seen similar images during "
               "training, so this is NOT an independent test and may overestimate real-world accuracy.")
    c = st.columns(4)
    c[0].markdown(kpi("Accuracy", f"{res['accuracy']:.2%}"), unsafe_allow_html=True)
    c[1].markdown(kpi("Macro precision", f"{res['macro_precision']:.2%}"), unsafe_allow_html=True)
    c[2].markdown(kpi("Macro recall", f"{res['macro_recall']:.2%}"), unsafe_allow_html=True)
    c[3].markdown(kpi("Macro F1", f"{res['macro_f1']:.2%}"), unsafe_allow_html=True)

    pc = pd.DataFrame(res["per_class"]).sort_values("f1")
    fig = px.bar(pc, x="f1", y="label", orientation="h", color="f1",
                 color_continuous_scale=["#B7E4C7", "#1B4332"], title="Per-class F1-score")
    show_plot(style_fig(fig, max(380, 22 * len(pc))), "f1_chart")
    show_df(pc.sort_values("label"))

    labels = res["labels"]
    short = [parse_label(l).display[:28] for l in labels]
    fig = go.Figure(go.Heatmap(z=res["confusion_matrix"], x=short, y=short, colorscale="Greens"))
    fig.update_layout(title="Confusion matrix (rows = true, columns = predicted)",
                      yaxis=dict(autorange="reversed"))
    show_plot(style_fig(fig, 700), "cm_chart")


@st.cache_data(ttl=60, show_spinner=False)
def count_local_dataset() -> pd.DataFrame:
    rows = []
    if LOCAL_DATASET_DIR.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for folder in sorted(p for p in LOCAL_DATASET_DIR.iterdir() if p.is_dir()):
            n = sum(1 for f in folder.iterdir() if f.suffix.lower() in exts)
            rows.append({"Class folder": folder.name, "Images": n})
    return pd.DataFrame(rows)


def page_dataset() -> None:
    hero("Dataset Explorer", "The 38 classes the model can recognise, read directly from its config file.")
    disclaimer()
    try:
        id2label = read_id2label()
    except (ModelNotFoundError, ModelLoadError):
        st.info("Class list unavailable until the model files are downloaded (see the Diagnose page).")
        id2label = {}

    if id2label:
        rows = []
        for i in sorted(id2label):
            p = parse_label(id2label[i])
            rows.append({"ID": i, "Crop": p.crop, "Condition": p.condition,
                         "Type": "Healthy" if p.is_healthy else "Diseased/pest", "Raw label": p.raw})
        df = pd.DataFrame(rows)

        c = st.columns(4)
        c[0].markdown(kpi("Classes", str(len(df))), unsafe_allow_html=True)
        c[1].markdown(kpi("Crops", str(df["Crop"].nunique())), unsafe_allow_html=True)
        c[2].markdown(kpi("Healthy classes", str((df["Type"] == "Healthy").sum())), unsafe_allow_html=True)
        c[3].markdown(kpi("Disease/pest classes", str((df["Type"] != "Healthy").sum())), unsafe_allow_html=True)

        g1, g2 = st.columns(2)
        with g1:
            per_crop = df.groupby("Crop").size().reset_index(name="Classes").sort_values("Classes")
            fig = px.bar(per_crop, x="Classes", y="Crop", orientation="h", title="Classes per crop",
                         color_discrete_sequence=["#2D6A4F"])
            show_plot(style_fig(fig, 420), "per_crop")
        with g2:
            fig = px.pie(df, names="Type", hole=0.55, title="Healthy vs diseased classes",
                         color="Type", color_discrete_map={"Healthy": "#74C69D", "Diseased/pest": "#1B4332"})
            show_plot(style_fig(fig, 420), "type_pie")

        crops = st.multiselect("Filter by crop", sorted(df["Crop"].unique()))
        query = st.text_input("Search conditions", placeholder="e.g. blight")
        view = df[df["Crop"].isin(crops)] if crops else df
        if query:
            view = view[view["Condition"].str.contains(query, case=False, na=False)]
        show_df(view)

    st.markdown("#### Where the training data comes from")
    st.markdown(
        "- **PlantVillage** - Hughes & Salathé (2015), *An open access repository of images on plant health "
        "to enable the development of mobile disease diagnostics*, arXiv:1511.08060.\n"
        "- The model card states the model was fine-tuned on the "
        "[Kaggle 'New Plant Diseases Dataset'](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset), "
        "a version of PlantVillage. Check the Kaggle page for exact image counts and how it was prepared; "
        "this project does **not** state image counts it has not verified.\n"
        "- Images are mostly single leaves photographed on plain backgrounds, which differs from messy field photos.")

    st.markdown("#### Your local dataset folder (optional)")
    local = count_local_dataset()
    if local.empty:
        st.markdown(f"No images found in `{LOCAL_DATASET_DIR}`. This is optional and only used for "
                    "`evaluate_local.py`.")
    else:
        st.metric("Local images", int(local["Images"].sum()))
        fig = px.bar(local, x="Images", y="Class folder", orientation="h",
                     color_discrete_sequence=["#40916C"], title="Images per local class folder")
        show_plot(style_fig(fig, max(300, 20 * len(local))), "local_ds")


def page_methodology(loaded) -> None:
    hero("Project Methodology", "How AgroVision AI turns a leaf photo into a cautious suggestion.")
    disclaimer()

    steps = [("Upload", "Image is validated: type, size, corruption, minimum dimensions (Pillow)."),
             ("Quality check", "OpenCV estimates sharpness, brightness and green area as warnings."),
             ("Pre-process", "The model's own image processor resizes, crops to 224x224 and normalises."),
             ("Inference", "MobileNetV2 runs on the CPU and outputs scores for 38 classes."),
             ("Interpret", "Top-3 shown; thresholds flag low or ambiguous results; reference notes added.")]
    cols = st.columns(len(steps))
    for i, (col, (t, d)) in enumerate(zip(cols, steps), 1):
        col.markdown(f'<div class="step"><div class="n">{i}</div><br><b>{esc(t)}</b>'
                     f'<div style="font-size:.85rem;color:#4A5F55;margin-top:.3rem;">{esc(d)}</div></div>',
                     unsafe_allow_html=True)

    st.markdown("### Model facts")
    fb = " (fallback defaults in use)" if (loaded and loaded.processor_is_fallback) else ""
    facts = pd.DataFrame([
        ("Model", MODEL_REPO_ID),
        ("Source", MODEL_PAGE_URL),
        ("Pinned revision", MODEL_REVISION),
        ("Architecture", "MobileNetV2 1.0, 224 (fine-tuned from google/mobilenet_v2_1.0_224)"),
        ("Format / framework", "PyTorch weights via Hugging Face transformers (not TensorFlow)"),
        ("Task", "38-class crop-disease image classification (PlantVillage)"),
        ("License", "Listed as 'other' on Hugging Face - terms unclear; weights are not redistributed "
                    "by this project, they are downloaded from the source. Check before any commercial use."),
        ("Hardware", "CPU only; no GPU needed"),
        ("Image processor", f"From preprocessor_config.json{fb}"),
    ], columns=["Item", "Detail"])
    show_df(facts)

    st.markdown("### Decision thresholds used by this app")
    st.markdown(f"- Confidence >= {predict_mod.HIGH_CONFIDENCE:.0%}: *high*\n"
                f"- {predict_mod.LOW_CONFIDENCE:.0%} to {predict_mod.HIGH_CONFIDENCE:.0%}: *moderate*\n"
                f"- Below {predict_mod.LOW_CONFIDENCE:.0%}: *low* - flagged unreliable\n"
                f"- Top-2 gap below {predict_mod.AMBIGUOUS_MARGIN:.0%}: flagged *ambiguous*\n\n"
                "These thresholds are the project's own engineering choices, **not calibrated** against "
                "measured data. Softmax scores from neural networks are often over-confident.")

    st.markdown("### Limitations")
    st.markdown(
        "- Only 14 crops / 38 classes. Anything else (other crops, weeds, non-plants) is forced into one of them.\n"
        "- No 'not a leaf' or 'unknown disease' class exists, so the green-area check is only a hint.\n"
        "- Trained on PlantVillage-style images; field photos, multiple leaves and complex backgrounds reduce reliability.\n"
        "- Visual symptoms of different problems (diseases, nutrient deficiency, pests, herbicide damage) overlap.\n"
        "- Reference notes are general and educational, with no chemical names or doses.")

    st.markdown("### Future enhancements (optional, not required)")
    st.markdown("- Fine-tune on your own field photos (needs labelled data and more compute/time).\n"
                "- Add Grad-CAM heat-maps to show which leaf regions influenced the prediction.\n"
                "- Calibrate confidence and add an out-of-distribution/'not a leaf' detector.\n"
                "- Evaluate on an independent field-photo test set.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    with st.sidebar:
        html('<div class="brand"><span class="logo">🌿</span><span class="name">AgroVision AI</span></div>'
             '<div class="brand-sub">Crop Disease Detection System</div>')
        page = st.radio("Navigate", ["🔬 Diagnose", "📊 Model Performance", "🗂️ Dataset Explorer",
                                     "📘 Methodology"], label_visibility="collapsed")
        st.markdown("---")
        loaded, err = get_loaded_or_none()
        if loaded:
            st.success("Model ready (offline)")
            st.caption(f"{len(loaded.id2label)} classes · CPU")
        elif err == "missing":
            st.warning("Model not downloaded")
        else:
            st.error("Model failed to load")
        st.markdown("---")
        st.caption("⚠️ Not a definitive agricultural diagnosis. Consult a local expert.")

    if loaded is None and page.endswith("Diagnose"):
        hero("Crop Disease Detection", "Setup needed before the first prediction.")
        disclaimer()
        if err == "missing":
            setup_panel()
        else:
            st.error(err)
            st.info("Fix: delete the folder `models/plant_disease_mobilenetv2`, restart the app and download again.")
        return

    if page.endswith("Diagnose"):
        page_diagnose(loaded)
    elif page.endswith("Model Performance"):
        page_performance(loaded)
    elif page.endswith("Dataset Explorer"):
        page_dataset()
    else:
        page_methodology(loaded)


main()
