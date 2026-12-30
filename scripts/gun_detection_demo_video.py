import gradio as gr
import torch
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from torchvision.transforms.functional import to_tensor, resize
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    ssdlite320_mobilenet_v3_large
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import YOLO
import time
import tempfile
import os

# ====================== Paths ======================
ROOT = Path(__file__).resolve().parent.parent
YOLO_WEIGHTS = ROOT / "results/YOLO11n_Gun_Experiment_01/weights/best.pt"
FASTER_WEIGHTS = ROOT / "results/FasterRCNN_Gun_Experiment_02/last.pth"
SSDLITE_WEIGHTS = ROOT / "results/SSDLite_Gun_Experiment_03/last.pth"

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print("Loading models... Please wait")

# 1. YOLO11n
yolo_model = YOLO(str(YOLO_WEIGHTS))

# 2. Faster R-CNN
faster_model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, min_size=416, max_size=416)
in_features = faster_model.roi_heads.box_predictor.cls_score.in_features
faster_model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
faster_model.load_state_dict(torch.load(FASTER_WEIGHTS, map_location=DEVICE))
faster_model.to(DEVICE).eval()

# 3. SSDLite
ssdlite_model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
ssdlite_model.load_state_dict(torch.load(SSDLITE_WEIGHTS, map_location=DEVICE))
ssdlite_model.to(DEVICE).eval()

print("All models loaded successfully!")

def draw_boxes_pil(image, boxes, scores, color=(0, 255, 0)):
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except:
        font = ImageFont.load_default()

    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = map(int, box)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"Gun {score:.2f}"
        text_bbox = draw.textbbox((x1, y1 - 22), label, font=font)
        draw.rectangle(text_bbox, fill=color)
        draw.text((x1, y1 - 22), label, fill="black", font=font)
    return image

def predict_yolo(image, conf=0.4):
    results = yolo_model.predict(image, conf=conf, verbose=False)[0]
    boxes = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()
    return boxes, scores

def predict_faster(image, conf=0.4):
    img_tensor = resize(to_tensor(image), [416, 416]).to(DEVICE)
    with torch.no_grad():
        output = faster_model([img_tensor])[0]
    keep = output["scores"] >= conf
    boxes = output["boxes"][keep].cpu().numpy()
    scores = output["scores"][keep].cpu().numpy()
    w, h = image.size
    boxes[:, [0, 2]] *= w / 416
    boxes[:, [1, 3]] *= h / 416
    return boxes, scores

def predict_ssdlite(image, conf=0.4):
    img_tensor = resize(to_tensor(image), [320, 320]).to(DEVICE)
    with torch.no_grad():
        output = ssdlite_model([img_tensor])[0]
    keep = output["scores"] >= conf
    boxes = output["boxes"][keep].cpu().numpy()
    scores = output["scores"][keep].cpu().numpy()
    w, h = image.size
    boxes[:, [0, 2]] *= w / 320
    boxes[:, [1, 3]] *= h / 320
    return boxes, scores

def process_image(image, model_name, conf):
    if image is None:
        return None, "Please upload an image."

    start = time.time()
    if model_name == "YOLO11n":
        boxes, scores = predict_yolo(image, conf)
        color = (0, 200, 0)
    elif model_name == "Faster R-CNN":
        boxes, scores = predict_faster(image, conf)
        color = (0, 120, 255)
    else:
        boxes, scores = predict_ssdlite(image, conf)
        color = (255, 140, 0)

    latency = (time.time() - start) * 1000
    result = draw_boxes_pil(image.copy(), boxes, scores, color)

    info = f"**Model:** {model_name}  \n**Detections:** {len(boxes)}  \n**Latency:** {latency:.1f} ms  \n**Confidence:** {conf}"
    return result, info

def process_video(video_path, model_name, conf, max_frames=150):
    if video_path is None:
        return None, "Please upload a video."

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Could not open video."

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Output video
    temp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = temp_out.name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    frame_count = 0
    total_detections = 0
    start_time = time.time()

    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert to PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)

        if model_name == "YOLO11n":
            boxes, scores = predict_yolo(pil_img, conf)
            color = (0, 200, 0)
        elif model_name == "Faster R-CNN":
            boxes, scores = predict_faster(pil_img, conf)
            color = (0, 120, 255)
        else:
            boxes, scores = predict_ssdlite(pil_img, conf)
            color = (255, 140, 0)

        total_detections += len(boxes)

        # Draw on OpenCV frame
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color[::-1], 2)  # BGR
            label = f"Gun {score:.2f}"
            cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color[::-1], 2)

        writer.write(frame)
        frame_count += 1

    cap.release()
    writer.release()

    elapsed = time.time() - start_time
    info = f"""
**Model:** {model_name}  
**Frames processed:** {frame_count}  
**Total detections:** {total_detections}  
**Processing time:** {elapsed:.1f} s  
**Confidence:** {conf}
"""
    return out_path, info

# ====================== Gradio Interface ======================
with gr.Blocks(title="Gun Detection Demo") as demo:
    gr.Markdown("# Firearm Detection Prototype")
    gr.Markdown("Supports both **Images** and **Videos**. Select a model and upload media.")

    model_dropdown = gr.Dropdown(
        choices=["YOLO11n", "Faster R-CNN", "SSDLite320"],
        value="YOLO11n",
        label="Select Model"
    )
    conf_slider = gr.Slider(0.1, 0.9, value=0.4, step=0.05, label="Confidence Threshold")

    with gr.Tab("Image Detection"):
        with gr.Row():
            input_image = gr.Image(type="pil", label="Upload Image")
            output_image = gr.Image(type="pil", label="Detection Result")
        image_info = gr.Markdown()
        btn_image = gr.Button("Detect Guns in Image", variant="primary")

        btn_image.click(
            fn=process_image,
            inputs=[input_image, model_dropdown, conf_slider],
            outputs=[output_image, image_info]
        )

    with gr.Tab("Video Detection"):
        with gr.Row():
            input_video = gr.Video(label="Upload Video")
            output_video = gr.Video(label="Detection Result")
        video_info = gr.Markdown()
        btn_video = gr.Button("Detect Guns in Video", variant="primary")

        btn_video.click(
            fn=process_video,
            inputs=[input_video, model_dropdown, conf_slider],
            outputs=[output_video, video_info]
        )

    gr.Markdown("---")
    gr.Markdown("**Models trained on Gun_Detection_15K** | Master Thesis Project")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7862, share=False)
