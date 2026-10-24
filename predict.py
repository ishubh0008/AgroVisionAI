from model_utils import load_model, preprocess_image, CLASS_NAMES, ModelLoadError
import torch

def predict_image(image):
    model = load_model()
    tensor = preprocess_image(image)
    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    k = min(3, len(CLASS_NAMES))
    scores, indices = torch.topk(probs, k=k)
    top = [{"label": CLASS_NAMES[int(i)], "score": float(s)} for s, i in zip(scores, indices)]
    return {"label": top[0]["label"], "confidence": top[0]["score"], "top3": top}
