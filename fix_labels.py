import os
from pathlib import Path

def fix_labels(labels_dir):
    print(f"Fixing labels in {labels_dir}...")
    for txt_file in Path(labels_dir).glob('*.txt'):
        with open(txt_file, 'r') as f:
            lines = f.readlines()
        
        fixed = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 5:
                cls, x, y, w, h = parts
                # تأكد إن كل الأرقام بين 0 و 1 (Normalization)
                x = min(1.0, max(0.0, float(x)))
                y = min(1.0, max(0.0, float(y)))
                w = min(1.0, max(0.0, float(w)))
                h = min(1.0, max(0.0, float(h)))
                fixed.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
        
        with open(txt_file, 'w') as f:
            f.writelines(fixed)

if __name__ == "__main__":
    fix_labels('datasets/train/labels')
    fix_labels('datasets/valid/labels')
    print("Labels fixed successfully!")
