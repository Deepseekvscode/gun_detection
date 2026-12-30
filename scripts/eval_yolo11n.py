from ultralytics import YOLO
from pathlib import Path
import time
import torch

def main():
    model_path = "results/YOLO11n_Gun_Experiment_01/weights/best.pt"
    data_yaml = "Gun_Detection_15K/data.yaml"

    print("="*60)
    print("Evaluating YOLO11n")
    print("="*60)

    model = YOLO(model_path)

    # Official validation
    metrics = model.val(
        data=data_yaml,
        split="val",
        imgsz=416,
        batch=8,
        device=0,
        plots=True,
        save_json=True,
        project="results/evaluation",
        name="yolo11n_eval"
    )

    print("\n----- YOLO11n Results -----")
    print(f"mAP50-95 : {metrics.box.map:.4f}")
    print(f"mAP50    : {metrics.box.map50:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall   : {metrics.box.mr:.4f}")

    # Latency test
    dummy = torch.randn(1, 3, 416, 416).cuda()
    for _ in range(20):
        _ = model.predict(dummy, verbose=False)

    times = []
    for _ in range(100):
        start = time.time()
        _ = model.predict(dummy, verbose=False)
        torch.cuda.synchronize()
        times.append(time.time() - start)

    avg_ms = (sum(times) / len(times)) * 1000
    print(f"Avg Latency: {avg_ms:.2f} ms per image")
    print(f"FPS        : {1000/avg_ms:.1f}")

if __name__ == "__main__":
    main()
