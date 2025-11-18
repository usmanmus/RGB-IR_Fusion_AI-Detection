import os

# === Server-Side Configuration ===
os.environ["RANK"] = "-1"
os.environ["WORLD_SIZE"] = "1"
os.environ["LOCAL_RANK"] = "-1"

import json
import traceback
import shutil
from ultralytics import YOLO
import matplotlib.pyplot as plt

# === Paths and Configs ===
SERVER_WORKSPACE_ROOT = "/workspace"
BASE_DATA_DIR_ON_SERVER = os.path.join(SERVER_WORKSPACE_ROOT, "2_FEATURE_CrossVal_Folds")
YOLO_MODEL_PATH_ON_SERVER = os.path.join(SERVER_WORKSPACE_ROOT, "yolo11l.pt")
BASE_OUTPUT_DIR_ON_SERVER = os.path.join(SERVER_WORKSPACE_ROOT, "2_feature_yolo_training_output")
MODALITY = "2_feature"

feature_folders = [f"2_FEATURE{i+1}" for i in range(5)]
num_repeats = 10
CLASS_NAMES = ['active pig', 'resting pig', 'excreting pig']
NUM_CLASSES = len(CLASS_NAMES)

all_validation_metrics_per_run = []
total_successful_runs = 0

# === Load repeat-level seeds from file ===
SEED_FILE = os.path.join(SERVER_WORKSPACE_ROOT, "ten_repeat_seeds.json")
if not os.path.exists(SEED_FILE):
    raise FileNotFoundError(f"Seed file not found at: {SEED_FILE}")
with open(SEED_FILE, "r") as f:
    repeat_seeds = json.load(f)

if len(repeat_seeds) < num_repeats:
    raise ValueError(f"Seed file only contains {len(repeat_seeds)} seeds but {num_repeats} repeats are required.")

print(f"Loaded {num_repeats} repeat-level seeds: {repeat_seeds}")

# === Cross-Validation Loop ===
print(f"\nStarting YOLO Cross-Validation Training on Server")
print(f"Folds: {len(feature_folders)}, Repeats per Fold: {num_repeats}")
print(f"Data Folder: {BASE_DATA_DIR_ON_SERVER}")
print(f"Model Path: {YOLO_MODEL_PATH_ON_SERVER}\n")

for i in range(len(feature_folders)):
    validation_folder_name = feature_folders[i]
    training_folders = [folder for folder in feature_folders if folder != validation_folder_name]

    print(f"\nFold {i+1}/{len(feature_folders)}")
    print(f"    Validation Set: {validation_folder_name}")
    print(f"    Training Sets : {', '.join(training_folders)}")

    data_yaml_for_current_fold = os.path.join(BASE_DATA_DIR_ON_SERVER, f"data_fold{i}.yaml")
    if not os.path.exists(data_yaml_for_current_fold):
        print(f"Skipping fold {i+1}: data.yaml not found at {data_yaml_for_current_fold}")
        continue

    for repeat in range(num_repeats):
        run_name = f"fold_{i+1}_repeat_{repeat+1}"
        current_seed = repeat_seeds[repeat]

        print(f"\n--- Training: {run_name} | Seed: {current_seed} ---")

        try:
            if not os.path.exists(YOLO_MODEL_PATH_ON_SERVER):
                raise FileNotFoundError(f"YOLO model not found: {YOLO_MODEL_PATH_ON_SERVER}")
            model = YOLO(YOLO_MODEL_PATH_ON_SERVER)
            print(f"     YOLO model loaded.")
        except Exception as e:
            print(f"     Model load failed: {e}")
            traceback.print_exc()
            continue

        try:
            train_results = model.train(
                data=data_yaml_for_current_fold,
                epochs=100,
                imgsz=640,
                batch=4,
                patience=20,
                device=0,
                project=BASE_OUTPUT_DIR_ON_SERVER,
                name=run_name,
                plots=True,
                val=True,
                workers=8,
                seed=current_seed,

                # Safe geometric augmentations (modality-agnostic)
                degrees=10.0,
                translate=0.1,
                scale=0.5,
                shear=5.0,
                perspective=0.0005,
                fliplr=0.5,
                flipud=0.2,
                mosaic=1.0,
                cutmix=0.2,
                mixup=0.2,

                # Colour-specific and irrelevant augmentations turned off
                hsv_h=0.0,
                hsv_s=0.0,
                hsv_v=0.0,
                auto_augment='',
                bgr=0.0,
                erasing=0.0,
                copy_paste=0.0,

                # Ensuring deterministic, reproducible training
                rect=True,
                label_smoothing=0.0,
                deterministic=True,
                cache=False
            )

            # === Final Evaluation ===
            metrics = model.val(
                data=data_yaml_for_current_fold,
                split="val",
                save_json=True,
                device=0
            )
            all_validation_metrics_per_run.append(metrics)
            total_successful_runs += 1

            print(f"      Validation complete for {run_name}")
            print(f"        mAP@0.5-0.95: {metrics.box.map:.4f}")
            print(f"        mAP@0.5:      {metrics.box.map50:.4f}")
            print(f"        mAP@0.75:     {metrics.box.map75:.4f}")

            # === Rename results.csv ===
            results_dir = os.path.join(BASE_OUTPUT_DIR_ON_SERVER, run_name)
            old_results_path = os.path.join(results_dir, "results.csv")
            new_results_name = f"results_{MODALITY}_fold_{i+1}_repeat_{repeat+1}.csv"
            new_results_path = os.path.join(results_dir, new_results_name)

            if os.path.exists(old_results_path):
                os.rename(old_results_path, new_results_path)
                print(f"        Renamed results.csv to: {new_results_name}")
            else:
                print(f"        Warning: results.csv not found at: {old_results_path}")

            # === Rename results.png ===
            old_png_path = os.path.join(results_dir, "results.png")
            new_png_name = f"results_{MODALITY}_fold_{i+1}_repeat_{repeat+1}.png"
            new_png_path = os.path.join(results_dir, new_png_name)

            if os.path.exists(old_png_path):
                os.rename(old_png_path, new_png_path)
                print(f"        Renamed results.png to: {new_png_name}")
            else:
                print(f"        Warning: results.png not found at: {old_png_path}")

        except Exception as e:
            print(f"     Training/Validation failed for {run_name}: {e}")
            traceback.print_exc()

# === Final Summary ===
print(f"\nAll Cross-Validation Runs Completed.")
print(f"Total Successful Runs: {total_successful_runs}")

if all_validation_metrics_per_run:
    avg_map50 = sum([m.box.map50 for m in all_validation_metrics_per_run]) / len(all_validation_metrics_per_run)
    print(f"Average mAP@0.5 across {len(all_validation_metrics_per_run)} runs: {avg_map50:.4f}")
else:
    print("No validation metrics recorded.")

# print(f"\nAll training outputs saved to: {BASE_OUTPUT_DIR_ON_SERVER}")
