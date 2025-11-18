import os
import shutil
from pathlib import Path
import yaml

# === CONFIGURATION ===
RGB_CV_FOLDER = Path(r"C:\Users\HP\Desktop\Musa\RGB_CrossVal_Folds")
PIXEL2_IMAGE_FOLDER = Path(r"C:\Users\HP\Desktop\Musa\2_PIXEL2")
PIXEL2_LABEL_FOLDER = PIXEL2_IMAGE_FOLDER / "labels"
PIXEL2_OUTPUT_FOLDER = Path(r"C:\Users\HP\Desktop\Musa\2_PIXEL2_CrossVal_Folds")

NUM_FOLDS = 5
CLASS_NAMES = ['active pig', 'resting pig', 'excreting pig']
NUM_CLASSES = len(CLASS_NAMES)

# === CLEAN AND PREPARE OUTPUT FOLDER ===
if PIXEL2_OUTPUT_FOLDER.exists():
    shutil.rmtree(PIXEL2_OUTPUT_FOLDER)
PIXEL2_OUTPUT_FOLDER.mkdir(parents=True)

# === SPLIT PIXEL2 IMAGES BASED ON RGB FOLDS ===
print("\n Copying 2_PIXEL2 images + labels based on RGB folds...")

for fold_index in range(1, NUM_FOLDS + 1):
    rgb_fold = f"RGB{fold_index}"
    pixel2_fold = f"2_PIXEL2{fold_index}"

    rgb_images_dir = RGB_CV_FOLDER / rgb_fold / "images"
    pixel2_images_dir = PIXEL2_OUTPUT_FOLDER / pixel2_fold / "images"
    pixel2_labels_dir = PIXEL2_OUTPUT_FOLDER / pixel2_fold / "labels"

    pixel2_images_dir.mkdir(parents=True, exist_ok=False)
    pixel2_labels_dir.mkdir(parents=True, exist_ok=False)

    count = 0
    for rgb_img_path in rgb_images_dir.glob("*.tiff"):
        base_name = rgb_img_path.stem

        pixel2_img_path = PIXEL2_IMAGE_FOLDER / f"{base_name}.tiff"
        pixel2_label_path = PIXEL2_LABEL_FOLDER / f"{base_name}.txt"

        if not pixel2_img_path.exists():
            print(f" Missing pixel2 image: {pixel2_img_path}")
            continue
        if not pixel2_label_path.exists():
            print(f" Missing pixel2 label: {pixel2_label_path}")
            continue

        shutil.copy(pixel2_img_path, pixel2_images_dir / pixel2_img_path.name)
        shutil.copy(pixel2_label_path, pixel2_labels_dir / pixel2_label_path.name)
        count += 1

    print(f" 2_PIXEL2{fold_index}: Copied {count} images + labels")

# === CREATE data_foldX.yaml FILES ===
print("\n Generating data_foldX.yaml files for 2_PIXEL2...")

pixel2_fold_names = [f"2_PIXEL2{i+1}" for i in range(NUM_FOLDS)]

for i in range(NUM_FOLDS):
    val_fold = pixel2_fold_names[i]
    train_folds = [f for f in pixel2_fold_names if f != val_fold]

    data_yaml = {
        "path": "/workspace/2_PIXEL2_CrossVal_Folds",
        "train": [f"{fold}/images" for fold in train_folds],
        "val": f"{val_fold}/images",
        "nc": NUM_CLASSES,
        "names": CLASS_NAMES
    }

    yaml_path = PIXEL2_OUTPUT_FOLDER / f"data_fold{i}.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    print(f" Created: {yaml_path}")

print("\n 2_PIXEL2 dataset splitting and YAML generation complete!")
print(f" Ready for training at: {PIXEL2_OUTPUT_FOLDER}")
