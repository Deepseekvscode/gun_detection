from ultralytics import YOLO
from pathlib import Path

def main():
    model = YOLO("yolo11n.pt")

    model.train(
        data=str(Path("Gun_Detection_15K/data.yaml").resolve()),
        epochs=30,
        imgsz=416,
        batch=8,
        device=0,
        workers=4,
        seed=42,
        amp=True,
        plots=True,
        project=str(Path("results").resolve()),
        name="YOLO11n_Gun_Experiment_01"
    )

if __name__ == "__main__":
    main()
