import os

# === Server Config ===
os.environ["RANK"] = "-1"
os.environ["WORLD_SIZE"] = "1"
os.environ["LOCAL_RANK"] = "-1"

import json
import traceback
import shutil
import random
import numpy as np
import torch
from ultralytics import RTDETR
import matplotlib.pyplot as plt

# === Paths and Constants ===
SERVER_ROOT = "/workspace"
DATA_DIR = os.path.join(SERVER_ROOT, "RGB_CrossVal_Folds")
MODEL_PATH = os.path.join(SERVER_ROOT, "rtdetr-l.pt")
OUTPUT_ROOT = os.path.join(SERVER_ROOT, "rgb_rtdetr_training_output")
SEED_FILE = os.path.join(SERVER_ROOT, "ten_repeat_seeds.json")

rgb_folds = [f"RGB{i+1}" for i in range(5)]
num_reps = 10 
CLASS_NAMES = ['active pig', 'resting pig', 'excreting pig']

# === Load repeat-level seeds ===
if not os.path.exists(SEED_FILE):
    raise FileNotFoundError(f"Missing seeds: {SEED_FILE}")
with open(SEED_FILE, "r") as f:
    repeat_seeds = json.load(f)

if len(repeat_seeds) < num_reps:
    raise ValueError(f"Seed file contains {len(repeat_seeds)} seeds, but {num_reps} required.")

print(" Seeds loaded:", repeat_seeds)

# === Prepare output ===
metrics_all = []
success_count = 0
print("\n Starting RT-DETR-L Cross-Validation")

# === Main Training Loop ===
for fold_index, val_fold in enumerate(rgb_folds):
    train_folds = [f for f in rgb_folds if f != val_fold]
    data_yaml = os.path.join(DATA_DIR, f"data_fold{fold_index}.yaml")
    if not os.path.exists(data_yaml):
        print(f" Missing YAML for fold {fold_index+1}, skipping.")
        continue

    for rep in range(num_reps):
        seed = repeat_seeds[rep]
        run_name = f"rtdetrL_fold{fold_index+1}_rep{rep+1}"
        print(f"\n Run: {run_name} | Seed: {seed}")

        # === Set global reproducibility flags ===
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

        # === Load model ===
        try:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
            model = RTDETR(MODEL_PATH)
            print(" Model loaded.")
        except Exception as e:
            print(" Model load error:", e)
            traceback.print_exc()
            continue

        # === Train model with FAIR AUGMENTATIONS ===
        try:
            model.train(
                data=data_yaml,
                epochs=100,
                imgsz=640,
                batch=4,
                patience=20,
                device=0,
                project=OUTPUT_ROOT,
                name=run_name,
                plots=True,
                val=True,
                workers=8,
                seed=seed,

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

                # Colour-dependent or irrelevant augmentations OFF
                hsv_h=0.0,
                hsv_s=0.0,
                hsv_v=0.0,
                auto_augment='',
                bgr=0.0,
                erasing=0.0,
                copy_paste=0.0,

                # Deterministic Settings (deterministic=True here doesn’t fully guarantee determinism due to grid sampling, interpolation, and attention dropout)
                rect=True,
                label_smoothing=0.0,
                deterministic=True,
                cache=False
            )

            # === Validate model ===
            metrics = model.val(data=data_yaml, split="val", save_json=True, device=0)
            metrics_all.append(metrics)
            success_count += 1
            print(f" Completed: {run_name}")
            print(f"    mAP@0.5‑0.95 = {metrics.box.map:.4f}, mAP@0.5 = {metrics.box.map50:.4f}")

            # === Rename results.csv ===
            results_dir = os.path.join(OUTPUT_ROOT, run_name)
            old_csv = os.path.join(results_dir, "results.csv")
            new_csv = os.path.join(results_dir, f"results_rtdetrL_{run_name}.csv")
            if os.path.exists(old_csv):
                os.rename(old_csv, new_csv)
                print(" Renamed results.csv to:", os.path.basename(new_csv))
            else:
                print(" Warning: results.csv not found.")

            # === Rename results.png ===
            old_png = os.path.join(results_dir, "results.png")
            new_png = os.path.join(results_dir, f"results_rtdetrL_{run_name}.png")
            if os.path.exists(old_png):
                os.rename(old_png, new_png)
                print(" Renamed results.png to:", os.path.basename(new_png))
            else:
                print(" Warning: results.png not found.")

        except Exception as e:
            print(" Error during run:", e)
            traceback.print_exc()

# === Summary ===
print(f"\n Done: {success_count} successful runs.")
if metrics_all:
    avg_map50 = sum(m.box.map50 for m in metrics_all) / len(metrics_all)
    print(f" Average mAP@0.5 across runs = {avg_map50:.4f}")
else:
    print(" No successful runs recorded.")

print(f" All outputs saved to: {OUTPUT_ROOT}")
