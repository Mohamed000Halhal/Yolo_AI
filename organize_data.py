import os
import shutil
from pathlib import Path

# الإعدادات
SOURCE_ROOT = Path("imge dataset")
TARGET_ROOT = Path("datasets")

# خريطة الفئات بناءً على المجلد (Remapping)
# metal -> 0
# plastic -> 1
# paper -> 2

def organize():
    # إنشاء المجلدات المطلوبة
    for split in ["train", "valid", "test"]:
        (TARGET_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (TARGET_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]
    moved_count = 0

    for img_path in SOURCE_ROOT.rglob("*"):
        if img_path.suffix.lower() in image_extensions:
            label_path = img_path.with_suffix(".txt")
            
            # محاولة العثور على ملف التسمية إذا لم يكن بجانب الصورة
            if not label_path.exists():
                # التحقق من هيكلية roboflow (images/labels)
                possible_label = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
                if possible_label.exists():
                    label_path = possible_label

            if label_path.exists():
                path_str = str(img_path).lower()
                split = "train"
                if "valid" in path_str:
                    split = "valid"
                elif "test" in path_str:
                    split = "test"
                
                # تحديد الفئة بناءً على المجلد
                target_class = None
                if "plastic" in path_str:
                    source_class_to_map = "0"
                    target_class = "1"
                elif "metal" in path_str:
                    source_class_to_map = "0"
                    target_class = "0"
                elif "paper" in path_str:
                    source_class_to_map = "22"
                    target_class = "2"

                if target_class is None:
                    continue # أو تخطي إذا لم نتمكن من تحديد النوع

                # نسخ الصورة
                shutil.copy(img_path, TARGET_ROOT / split / "images" / img_path.name)
                
                # معالجة ملف التسمية (Remapping and Normalization)
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                
                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5: # قد تكون هناك بيانات إضافية في بعض التنسيقات
                        # Remapping class ID
                        if parts[0] == source_class_to_map:
                            parts[0] = target_class
                        
                        # Normalization (0.0 to 1.0) and validation
                        try:
                            cls = parts[0]
                            x = min(1.0, max(0.0, float(parts[1])))
                            y = min(1.0, max(0.0, float(parts[2])))
                            w = min(1.0, max(0.0, float(parts[3])))
                            h = min(1.0, max(0.0, float(parts[4])))
                            
                            new_lines.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
                        except ValueError:
                            continue # تخطي الأسطر غير الصالحة
                
                with open(TARGET_ROOT / split / "labels" / label_path.name, 'w') as f:
                    f.writelines(new_lines)
                
                moved_count += 1

    print(f"\nScan, Remap, and Normalization complete.")
    print(f"Total pairs processed: {moved_count}")

if __name__ == "__main__":
    organize()

