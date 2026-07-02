import os
import torch
from torchvision import models, transforms
from PIL import Image
import sys

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# PATH FIX (IMPORTANT)
# =========================
import sys

def resource_path(relative_path):
    """ Works for both dev and PyInstaller """
    try:
        base_path = sys._MEIPASS  # PyInstaller temp folder
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)
CHEST_MODEL_PATH = resource_path("models/chestXrays_model.pth")
LIMB_MODEL_PATH = resource_path("models/limbXrays_model.pth")
# =========================
# LOAD MODELS ONCE
# =========================
chest_model = models.efficientnet_b0()
chest_model.classifier[1] = torch.nn.Linear(
    chest_model.classifier[1].in_features, 4
)
chest_model.load_state_dict(torch.load(CHEST_MODEL_PATH, map_location=DEVICE))
chest_model.to(DEVICE)
chest_model.eval()

limb_model = models.efficientnet_b0()
limb_model.classifier[1] = torch.nn.Linear(
    limb_model.classifier[1].in_features, 2
)
limb_model.load_state_dict(torch.load(LIMB_MODEL_PATH, map_location=DEVICE))
limb_model.to(DEVICE)
limb_model.eval()

# =========================
# TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

CHEST_CLASSES = ["COVID", "NORMAL", "PNEUMONIA", "TB"]
LIMB_CLASSES = ["FRACTURE", "NORMAL"]

# =========================
# PREDICT
# =========================
def predict_chest(image_path):
    img = Image.open(image_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = chest_model(input_tensor)
        probs = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)

    return CHEST_CLASSES[pred.item()], conf.item()*100, chest_model, input_tensor


def predict_limb(image_path):
    img = Image.open(image_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = limb_model(input_tensor)
        probs = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)

    return LIMB_CLASSES[pred.item()], conf.item()*100, limb_model, input_tensor