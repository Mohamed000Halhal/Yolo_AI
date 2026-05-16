import os
from pathlib import Path

# Fix for PermissionError on AppData\Roaming\Ultralytics
# MUST BE DONE BEFORE IMPORTING ULTRALYTICS
_ROOT = Path(__file__).resolve().parent
_ULTRA_CFG = _ROOT / ".ultralytics"
_ULTRA_CFG.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(_ULTRA_CFG)
os.environ["YOLO_SETTINGS_PATH"] = str(_ULTRA_CFG / "settings.json")

from ultralytics import YOLO

def main():
    # Load a pretrained model
    model = YOLO('yolov8n.pt')

    # Train the model
    results = model.train(
        data=r'D:\rust\yolo\dataset_balanced.yaml',
        epochs=15,
        imgsz=640,
        batch=16,
        workers=2,
        name='train_balanced',
        overlap_mask=False
    )

    print("Training complete. Results saved in runs/detect/train_balanced")

if __name__ == '__main__':
    main()
