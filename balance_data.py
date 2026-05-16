import os
import shutil
import random
from pathlib import Path

# Paths
source_dir = Path(r"D:\rust\yolo\datasets")
target_dir = Path(r"D:\rust\yolo\datasets_balanced")

# Create target directories
for split in ['train', 'valid', 'test']:
    (target_dir / split / 'images').mkdir(parents=True, exist_ok=True)
    (target_dir / split / 'labels').mkdir(parents=True, exist_ok=True)

def balance_split(split_name):
    print(f"Balancing {split_name}...")
    img_dir = source_dir / split_name / 'images'
    lbl_dir = source_dir / split_name / 'labels'
    
    # Collect files per class
    # Note: Images can have multiple classes, but we'll categorize by the main one for simplicity
    # or just collect all images that contain at least one of the minority classes.
    
    class_files = {0: [], 1: [], 2: [], 3: []}
    
    label_files = list(lbl_dir.glob("*.txt"))
    for lbl_file in label_files:
        with open(lbl_file, 'r') as f:
            classes = set()
            for line in f:
                cls = int(line.split()[0])
                classes.add(cls)
            
            # Add to lists
            for cls in classes:
                if cls in class_files:
                    class_files[cls].append(lbl_file.stem)

    # In our case: Metal(0), Plastic(1), Paper(2)
    # Counts were: Metal: 1377, Plastic: 810, Paper: 5081
    
    # Strategy: Keep all 0 and 1. Sample 2 to match max(0, 1) * 1.5 maybe?
    # Let's target around 1500 images for Paper if possible.
    
    minority_stems = set(class_files[0] + class_files[1])
    paper_only_stems = set(class_files[2]) - minority_stems
    
    target_paper_count = max(len(class_files[0]), len(class_files[1]))
    if target_paper_count == 0: target_paper_count = 1000 # fallback
    
    sampled_paper_stems = random.sample(list(paper_only_stems), min(len(paper_only_stems), target_paper_count))
    
    final_stems = minority_stems.union(set(sampled_paper_stems))
    
    print(f"Original Paper: {len(paper_only_stems)}, Sampled: {len(sampled_paper_stems)}")
    print(f"Total images for {split_name}: {len(final_stems)}")
    
    # Copy files
    for stem in final_stems:
        # Copy image (try multiple extensions)
        found = False
        for ext in ['.jpg', '.jpeg', '.png', '.JPG']:
            img_path = img_dir / (stem + ext)
            if img_path.exists():
                shutil.copy(img_path, target_dir / split_name / 'images' / (stem + ext))
                found = True
                break
        
        # Copy label
        lbl_path = lbl_dir / (stem + ".txt")
        if lbl_path.exists():
            shutil.copy(lbl_path, target_dir / split_name / 'labels' / (stem + ".txt"))

# Run balancing
balance_split('train')
balance_split('valid')

# Copy dataset.yaml and update path
with open(r"D:\rust\yolo\dataset.yaml", 'r') as f:
    lines = f.readlines()

with open(r"D:\rust\yolo\dataset_balanced.yaml", 'w') as f:
    for line in lines:
        if line.startswith('path:'):
            f.write('path: D:/rust/yolo/datasets_balanced\n')
        else:
            f.write(line)

print("Balancing complete. Use 'dataset_balanced.yaml' for training.")
