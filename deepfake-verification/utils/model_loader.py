import torch
from utils.ensemble_model import EnsembleModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():

    # load ensemble architecture
    model = EnsembleModel(num_classes=2)

    # load trained weights
    checkpoint = torch.load(
        "model/deepfake_model_best.pth",
        map_location=device
    )

    # if saved as checkpoint dict
    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint, strict=False)

    model.to(device)
    model.eval()

    print("✅ Ensemble model loaded successfully")

    return model
