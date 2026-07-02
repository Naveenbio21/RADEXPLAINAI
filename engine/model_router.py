import os
from engine.predictor import predict_chest, predict_limb
from engine.gradcam_engine import generate_gradcam_qt

def route_model(xray_type, image_path):

    if "Chest" in xray_type:
        label, confidence, model, input_tensor = predict_chest(image_path)
    else:
        label, confidence, model, input_tensor = predict_limb(image_path)

    heatmap_pixmap, overlay_path = generate_gradcam_qt(
        model, input_tensor, image_path
    )

    return label, confidence, heatmap_pixmap, overlay_path