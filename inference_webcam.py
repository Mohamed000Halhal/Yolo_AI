import os
from pathlib import Path

# Fix for PermissionError on AppData\Roaming\Ultralytics
# MUST BE DONE BEFORE IMPORTING ULTRALYTICS
_ROOT = Path(__file__).resolve().parent
_ULTRA_CFG = _ROOT / ".ultralytics"
_ULTRA_CFG.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(_ULTRA_CFG)
os.environ["YOLO_SETTINGS_PATH"] = str(_ULTRA_CFG / "settings.json")
os.environ["YOLO_VERBOSE"] = "False"

import cv2
from ultralytics import YOLO

# Path to the best weights
weights_path = r"d:\rust\yolo\runs\detect\train_balanced-9\weights\best.pt"

if not os.path.exists(weights_path):
    print(f"Error: Weights not found at {weights_path}")
    exit(1)

# Load the model
model = YOLO(weights_path)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit(1)

print("Starting Python inference... Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run inference
    results = model.predict(frame, conf=0.6, show=False)

    # Visualize results
    annotated_frame = results[0].plot()

    # Display the frame
    cv2.imshow("YOLOv8 Python Inference", annotated_frame)

    # Break loop on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
