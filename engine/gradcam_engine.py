import torch
import numpy as np
import cv2
from PyQt6.QtGui import QPixmap, QImage
from PIL import Image
import os

def generate_gradcam_qt(model, input_tensor, image_path):

    target_layer = model.features[-1]

    gradients = []
    activations = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_full_backward_hook(backward_hook)

    output = model(input_tensor)
    pred_class = output.argmax(dim=1).item()

    loss = output[0, pred_class]
    model.zero_grad()
    loss.backward()

    grads = gradients[0][0].cpu().detach().numpy()
    acts = activations[0][0].cpu().detach().numpy()

    weights = np.mean(grads, axis=(1,2))
    cam = np.zeros(acts.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * acts[i]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224,224))
    cam = cam - cam.min()
    cam = cam / cam.max()

    # ORIGINAL IMAGE
    img = Image.open(image_path).resize((224,224))
    img_np = np.array(img)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

    # 🔴 RED BOX DETECTION
    _, thresh = cv2.threshold(np.uint8(cam*255), 180, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        if cv2.contourArea(cnt) > 200:
            x,y,w,h = cv2.boundingRect(cnt)
            cv2.rectangle(overlay, (x,y), (x+w,y+h), (255,0,0), 2)

    # SAVE IMAGE
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    reports_dir = os.path.join(BASE_DIR, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    overlay_path = os.path.join(reports_dir, "temp_overlay.png")
    cv2.imwrite(overlay_path, overlay)

    # CONVERT TO QPIXMAP
    h, w, ch = overlay.shape
    bytes_per_line = ch * w
    q_img = QImage(overlay.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

    handle_f.remove()
    handle_b.remove()

    return QPixmap.fromImage(q_img), overlay_path