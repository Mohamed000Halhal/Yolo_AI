import os
from pathlib import Path

# يجب أن يكون قبل استيراد ultralytics: تجنّب PermissionError على AppData\Roaming\Ultralytics
_ROOT = Path(__file__).resolve().parent
_ULTRA_CFG = _ROOT / ".ultralytics"
_ULTRA_CFG.mkdir(parents=True, exist_ok=True)

# تعيين متغيرات البيئة بشكل مباشر لضمان استخدام المجلد المحلي
os.environ["YOLO_CONFIG_DIR"] = str(_ULTRA_CFG)
os.environ["YOLO_SETTINGS_PATH"] = str(_ULTRA_CFG / "settings.json")

from ultralytics import YOLO

# ملف الإعدادات بجانب هذا السكربت
DATA_YAML = _ROOT / "dataset.yaml"

if not DATA_YAML.exists():
    print(f"Error: {DATA_YAML} not found!")
    exit(1)

if __name__ == '__main__':
    # 1. حمّل النموذج الجاهز (n = Nano، أخف نسخة)
    model = YOLO("yolov8n.pt")

    # 2. ابدأ التدريب
    try:
        model.train(
            data=str(DATA_YAML),
            epochs=5,
            imgsz=640,
            batch=16,
            patience=20,
            overlap_mask=False,  # ← مهم!
            workers=0,           # لتجنب مشاكل الذاكرة والـ Multiprocessing على ويندوز
            amp=False,           # GPU Quadro T1000 لا يدعم AMP بشكل جيد
        )
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        print("\nTip: Make sure your dataset is correctly organized and contains labels.")

