import os
import shutil
from pathlib import Path
import yaml

# === CONFIGURATION ===
RGB_CV_FOLDER = Path(r"C:\Users\HP\Desktop\Musa\RGB_CrossVal_Folds")
FEATURE_IMAGE_FOLDER = Path(r"C:\Users\HP\Desktop\Musa\2_FEATURE")
FEATURE_LABEL_FOLDER = FEATURE_IMAGE_FOLDER / "labels"
FEATURE_OUTPUT_FOLDER = Path(r"C:\Users\HP\Desktop\Musa\2_FEATURE_CrossVal_Folds")

NUM_FOLDS = 5
CLASS_NAMES = ['active pig', 'resting pig', 'excreting pig']
NUM_CLASSES = len(CLASS_NAMES)

# === CLEAN AND PREPARE OUTPUT FOLDER ===
if FEATURE_OUTPUT_FOLDER.exists():
    shutil.rmtree(FEATURE_OUTPUT_FOLDER)
FEATURE_OUTPUT_FOLDER.mkdir(parents=True)

# === SPLIT FEATURE IMAGES BASED ON RGB FOLDS ===
print("\n Copying 2_FEATURE images + labels based on RGB folds...")

for fold_index in range(1, NUM_FOLDS + 1):
    rgb_fold = f"RGB{fold_index}"
    feature_fold = f"2_FEATURE{fold_index}"

    rgb_images_dir = RGB_CV_FOLDER / rgb_fold / "images"
    feature_images_dir = FEATURE_OUTPUT_FOLDER / feature_fold / "images"
    feature_labels_dir = FEATURE_OUTPUT_FOLDER / feature_fold / "labels"

    feature_images_dir.mkdir(parents=True, exist_ok=False)
    feature_labels_dir.mkdir(parents=True, exist_ok=False)

    count = 0
    for rgb_img_path in rgb_images_dir.glob("*.tiff"):
        base_name = rgb_img_path.stem

        feature_img_path = FEATURE_IMAGE_FOLDER / f"{base_name}.tiff"
        feature_label_path = FEATURE_LABEL_FOLDER / f"{base_name}.txt"

        if not feature_img_path.exists():
            print(f" Missing feature image: {feature_img_path}")
            continue
        if not feature_label_path.exists():
            print(f" Missing feature label: {feature_label_path}")
            continue

        shutil.copy(feature_img_path, feature_images_dir / feature_img_path.name)
        shutil.copy(feature_label_path, feature_labels_dir / feature_label_path.name)
        count += 1

    print(f" 2_FEATURE{fold_index}: Copied {count} images + labels")

# === CREATE data_foldX.yaml FILES ===
print("\n Generating data_foldX.yaml files for 2_FEATURE...")

feature_fold_names = [f"2_FEATURE{i+1}" for i in range(NUM_FOLDS)]

for i in range(NUM_FOLDS):
    val_fold = feature_fold_names[i]
    train_folds = [f for f in feature_fold_names if f != val_fold]

    data_yaml = {
        "path": "/workspace/2_FEATURE_CrossVal_Folds",
        "train": [f"{fold}/images" for fold in train_folds],
        "val": f"{val_fold}/images",
        "nc": NUM_CLASSES,
        "names": CLASS_NAMES
    }

    yaml_path = FEATURE_OUTPUT_FOLDER / f"data_fold{i}.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    print(f" Created: {yaml_path}")

print("\n 2_FEATURE dataset splitting and YAML generation complete!")
print(f" Ready for training. Dataset path: {FEATURE_OUTPUT_FOLDER}")
