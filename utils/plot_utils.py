# utils/plot_utils.py
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torchcam.methods import GradCAM

os.makedirs('results/visuals', exist_ok=True)

def plot_ablation_table(data):
    import pandas as pd
    df = pd.DataFrame(data, columns=['Model', 'AP_small', 'Params (M)', 'FPS'])
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.axis('tight')
    ax.axis('off')
    table = ax.table(cellText=df.astype(str).values.tolist(), colLabels=df.columns, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.3, 2.2)
    plt.savefig('results/visuals/ablation_table.png', dpi=400, bbox_inches='tight')
    plt.close()

def plot_pr_curve(precision, recall, ap):
    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, label=f'AP_small = {ap:.3f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve (Small Objects)')
    plt.grid(True)
    plt.legend()
    plt.savefig('results/visuals/pr_curve.png', dpi=400, bbox_inches='tight')
    plt.close()

def plot_confusion_matrix(cm, classes):
    plt.figure(figsize=(12, 10))
    fmt = '.2f' if hasattr(cm, 'dtype') and cm.dtype != int else 'd'
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('Ground Truth')
    plt.title('Confusion Matrix')
    plt.savefig('results/visuals/confusion_matrix.png', dpi=400, bbox_inches='tight')
    plt.close()

def generate_cam(model, img_path, target_layer='model.23'):  # P2 layer in v11
    from torchvision import transforms

    if not os.path.exists(img_path):
        print(f"CAM skipped: image not found at {img_path}")
        return

    core = getattr(model, 'model', None)
    if core is None:
        print("CAM skipped: YOLO core model missing")
        return

    img = cv2.imread(img_path)
    if img is None:
        print(f"CAM skipped: failed to read image {img_path}")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    device = next(core.parameters()).device
    input_tensor = transforms.ToTensor()(img_rgb).unsqueeze(0).to(device)

    cam_extractor = GradCAM(core, target_layer=target_layer)
    out = core(input_tensor)
    cams = cam_extractor(out.squeeze(0).argmax().item(), out)
    cam = cams[0].cpu().numpy()
    cam = cv2.resize(cam, (img.shape[1], img.shape[0]))

    cam_min, cam_max = cam.min(), cam.max()
    if cam_max - cam_min < 1e-6:
        print("CAM skipped: near-constant activation")
        return
    cam = (cam - cam_min) / (cam_max - cam_min)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = heatmap * 0.4 + img_rgb * 0.6
    cv2.imwrite('results/visuals/gradcam_small_objects.png', cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR))

def viz_predictions(model, img_path, out_path='results/visuals/predictions.jpg'):
    if not os.path.exists(img_path):
        print(f"Prediction viz skipped: image not found at {img_path}")
        return

    img = cv2.imread(img_path)
    if img is None:
        print(f"Prediction viz skipped: failed to read image {img_path}")
        return

    results = model(img_path, verbose=False)[0]
    if not len(results.boxes):
        cv2.imwrite(out_path, img)
        return

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = box.conf.item()
        cls_id = int(box.cls.item())
        label = f'{results.names[cls_id]} {conf:.2f}'
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imwrite(out_path, img)
