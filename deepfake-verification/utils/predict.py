import torch
from PIL import Image
from torchvision import transforms
import cv2
import os

from utils.model_loader import load_model
from utils.gradcam_utils import generate_heatmap
from utils.explanation import generate_text_explanation
from utils.blockchain_check import verify_source

# -------------------------
# Device setup
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# Load ensemble model
# -------------------------
model = load_model()
model.to(device)
model.eval()

# -------------------------
# GradCAM target layer (ResNet branch of ensemble)
# -------------------------
target_layer = model.resnet.layer4[-1]

# -------------------------
# Image preprocessing
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -------------------------
# Prediction function
# -------------------------
def predict_image(path):

    # ✅ Blockchain verification
    if verify_source(path):
        return {
            "label": "AUTHENTIC",
            "confidence": 100,
            "explanation": "Source verified via blockchain.",
            "heatmap": None
        }

    # Load image
    img = Image.open(path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)

    # Model inference
    with torch.no_grad():
        outputs = model(input_tensor)

    # -------------------------
    # Classification
    # -------------------------
    # Ensemble model outputs 2 logits: [REAL, FAKE]
    probs = torch.softmax(outputs, dim=1)
    confidence, pred = torch.max(probs, dim=1)

    pred = pred.item()
    confidence = confidence.item()

    # Correct mapping for your ensemble:
    # 0 = REAL, 1 = FAKE
    label = "FAKE" if pred == 0 else "REAL"

    # -------------------------
    # Generate GradCAM heatmap
    # -------------------------
    try:
        heatmap = generate_heatmap(
            model,
            input_tensor,
            img.resize((224, 224)),
            target_layer
        )
        os.makedirs("static", exist_ok=True)
        heatmap_path = "static/heatmap.jpg"
        cv2.imwrite(heatmap_path, cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))
    except Exception as e:
        print("Heatmap error:", e)
        heatmap_path = None

    # -------------------------
    # Generate explanation text
    # -------------------------
    explanation = generate_text_explanation(label, confidence)

    return {
        "label": label,
        "confidence": round(confidence * 100, 2),
        "explanation": explanation,
        "heatmap": heatmap_path
    }
