import os
import shutil
import pandas as pd
import yaml
import cv2
import numpy as np
from pathlib import Path
from glob import glob

# === CONFIGURATION ===
CSV_PATH = Path(r"C:\Users\HP\Desktop\Musa\fixed_image_pairs.csv")
RGB_SPLIT_FOLDER = Path(r"C:\Users\HP\Desktop\Musa\RGB_CrossVal_Folds")
IR_IMAGE_FOLDER = Path(r"C:\Users\HP\Desktop\Musa\IR_new")
IR_LABEL_FOLDER = Path(r"C:\Users\HP\Desktop\Musa\IR_new\labels")
IR_OUTPUT_FOLDER = Path(r"C:\Users\HP\Desktop\Musa\IR_CrossVal_Folds")

CLASS_NAMES = ['active pig', 'resting pig', 'excreting pig']
NUM_CLASSES = len(CLASS_NAMES)
NUM_FOLDS = 5

# === CREATE OUTPUT FOLDERS ===
IR_OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# === LOAD CSV MAPPING ===
df = pd.read_csv(CSV_PATH)

# Convert both keys and values to str to match filenames
rgb_to_ir_map = {str(rgb): str(ir) for rgb, ir in zip(df["rgb_base"], df["ir_base"])}

# === COPY, CONVERT & SAVE IR IMAGES AND LABELS ===
for fold_index in range(1, NUM_FOLDS + 1):
    rgb_fold = f"RGB{fold_index}"
    ir_fold = f"IR{fold_index}"
    
    rgb_images_dir = RGB_SPLIT_FOLDER / rgb_fold / "images"
    ir_images_dir = IR_OUTPUT_FOLDER / ir_fold / "images"
    ir_labels_dir = IR_OUTPUT_FOLDER / ir_fold / "labels"
    
    if ir_images_dir.exists():
        shutil.rmtree(ir_images_dir)
    if ir_labels_dir.exists():
        shutil.rmtree(ir_labels_dir)
    ir_images_dir.mkdir(parents=True)
    ir_labels_dir.mkdir(parents=True)

    copied = 0
    for rgb_img_path in rgb_images_dir.glob("*.tiff"):
        rgb_base = rgb_img_path.stem
        if rgb_base not in rgb_to_ir_map:
            continue
        
        ir_base = rgb_to_ir_map[rgb_base]
        ir_img_path = IR_IMAGE_FOLDER / f"{ir_base}.tiff"
        ir_label_path = IR_LABEL_FOLDER / f"{ir_base}.txt"

        if ir_img_path.exists():
            img = cv2.imread(str(ir_img_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f" Could not load IR image: {ir_img_path}")
                continue

            # Since YOLO expects 8-bit images (uint8) with pixel values in the range [0, 255]
            # I rescaled all pixel values linearly to the [0, 255] range.
            # And then, we ensured the image is now uint8 type, which is required for further OpenCV processing.

            if img.dtype != np.uint8:
                img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8) 

            # === Apply CLAHE ===
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img_clahe = clahe.apply(img)

            # === Convert to 3-channel ===
            img_rgb = cv2.cvtColor(img_clahe, cv2.COLOR_GRAY2RGB)

            # === Save as .tiff ===
            converted_path = ir_images_dir / f"{ir_base}.tiff"
            cv2.imwrite(str(converted_path), img_rgb)

            # === Copy label ===
            if ir_label_path.exists():
                dst_label_path = ir_labels_dir / f"{ir_base}.txt"
                shutil.copy(ir_label_path, dst_label_path)

            copied += 1

    print(f" Fold {ir_fold}: Copied and converted {copied} IR images and labels")

# === GENERATE data.yaml FILES ===
print("\n Generating data.yaml files for IR folds ")
ir_folder_names = [f"IR{i+1}" for i in range(NUM_FOLDS)]

for i in range(NUM_FOLDS):
    val_folder = ir_folder_names[i]
    train_folders = [f for f in ir_folder_names if f != val_folder]

    data_config = {
        'path': '/workspace/IR_CrossVal_Folds',
        'train': [f"{f}/images" for f in train_folders],
        'val': f"{val_folder}/images",
        'nc': NUM_CLASSES,
        'names': CLASS_NAMES
    }

    yaml_path = IR_OUTPUT_FOLDER / f"data_fold{i}.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(data_config, f)

    print(f" Created: {yaml_path}")

print("\n IR image dataset prepared as 3-channel .TIFF files with CLAHE, YOLO-compatible with matching labels.")

# === VERIFY THAT ALL IMAGES ARE 3-CHANNEL ===
print("\n Verifying that all IR images are 3-channel RGB")

all_ok = True
for fold_name in ir_folder_names:
    image_folder = IR_OUTPUT_FOLDER / fold_name / "images"
    for image_path in glob(str(image_folder / "*.tiff")):
        img = cv2.imread(image_path)
        if img is None:
            print(f" Could not read: {image_path}")
            all_ok = False
            continue
        if len(img.shape) != 3 or img.shape[2] != 3:
            print(f" Not 3-channel: {image_path} | Shape: {img.shape}")
            all_ok = False

if all_ok:
    print("\n All IR images are 3-channel RGB.")
else:
    print("\n Some IR images are NOT 3-channel. Please fix them before training.")
