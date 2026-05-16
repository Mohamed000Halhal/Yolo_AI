import os
from pathlib import Path

# Fix for PermissionError on AppData\Roaming\Ultralytics
_ROOT = Path(__file__).resolve().parent
_ULTRA_CFG = _ROOT / ".ultralytics"
_ULTRA_CFG.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(_ULTRA_CFG)
os.environ["YOLO_SETTINGS_PATH"] = str(_ULTRA_CFG / "settings.json")

from ultralytics import YOLO

# Path to the best weights
weights_path = r"d:\rust\yolo\runs\detect\train-36\weights\best.pt"

if not os.path.exists(weights_path):
    print(f"Error: Weights not found at {weights_path}")
    exit(1)

# Load the model
model = YOLO(weights_path)

# Export the model to ONNX format
print("Exporting model to ONNX (basic)...")
model.export(format="onnx", imgsz=640)

print("Export completed successfully.")
