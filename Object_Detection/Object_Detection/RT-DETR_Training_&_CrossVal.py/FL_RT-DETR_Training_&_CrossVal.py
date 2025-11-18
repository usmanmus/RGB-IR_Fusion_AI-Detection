import os

# === Server Config (single GPU) ===
os.environ["RANK"] = "-1"
os.environ["WORLD_SIZE"] = "1"
os.environ["LOCAL_RANK"] = "-1"

import json
import csv
import traceback
import random
import numpy as np
import torch
from ultralytics import RTDETR

# =========================
# Paths & constants
# =========================
SERVER_ROOT = "/workspace"

# Dataset root with data_fold0.yaml ... data_fold4.yaml
DATA_DIR = os.path.join(SERVER_ROOT, "2_FEATURE_CrossVal_Folds_unregistered")

# RT-DETR weights
MODEL_PATH = os.path.join(SERVER_ROOT, "rtdetr-l.pt")

# Outputs (separate from YOLO’s folder)
OUTPUT_ROOT = os.path.join(SERVER_ROOT, "2_feature_unregistered_rtdetr")
os.makedirs(OUTPUT_ROOT, exist_ok=True)

# Seeds file
SEED_FILE = os.path.join(SERVER_ROOT, "ten_repeat_seeds.json")

# Fold names and repeats
feature_folds = [f"2_FEATURE_{i+1}" for i in range(5)]
num_reps = 10
MODALITY = "2_feature"
MODEL_TAG = "rtdetrL"

# =========================
# Load repeat-level seeds
# =========================
if not os.path.exists(SEED_FILE):
    raise FileNotFoundError(f"Missing seeds: {SEED_FILE}")
with open(SEED_FILE, "r") as f:
    repeat_seeds = json.load(f)
if len(repeat_seeds) < num_reps:
    raise ValueError(f"Seed file contains {len(repeat_seeds)} seeds, but {num_reps} required.")

print("\n[CFG]")
print("  Data dir :", DATA_DIR)
print("  Weights  :", MODEL_PATH)
print("  Output   :", OUTPUT_ROOT)
print("  Folds    :", ", ".join(feature_folds))
print("  Repeats  :", num_reps)
print("  Seeds    :", repeat_seeds)

# Summary CSV
summary_csv = os.path.join(OUTPUT_ROOT, f"summary_{MODALITY}_{MODEL_TAG}.csv")
if not os.path.exists(summary_csv):
    with open(summary_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "repeat", "seed", "map50_95", "map50", "map75", "run_dir"])

# =========================
# Train/val loop
# =========================
metrics_all = []
success_count = 0
print("\n[START] RT-DETR-L Cross-Validation")

for fold_index, val_fold in enumerate(feature_folds):
    train_folds = [f for f in feature_folds if f != val_fold]

    print(f"\n[Fold {fold_index+1}/5]")
    print(f"  Val:   {val_fold}")
    print(f"  Train: {', '.join(train_folds)}")

    data_yaml = os.path.join(DATA_DIR, f"data_fold{fold_index}.yaml")
    if not os.path.exists(data_yaml):
        print(f"[SKIP] Missing YAML for fold {fold_index+1}: {data_yaml}")
        continue

    for rep in range(num_reps):
        seed = repeat_seeds[rep]
        run_core = f"fold_{fold_index+1}_repeat_{rep+1}"
        run_name = f"{MODEL_TAG}_{run_core}"  # avoids clashing with YOLO runs
        print(f"\n--- Training {run_name} | Seed {seed} ---")

        # Reproducibility
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

        # Load model
        try:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
            model = RTDETR(MODEL_PATH)
            print("  [OK] Model loaded.")
        except Exception as e:
            print("  [ERR] Model load error:", e)
            traceback.print_exc()
            continue

        # Train (colour augs OFF, geometric augs ON; rect=False to allow mosaic)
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

                # Geometric, modality-safe augs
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

                # Disable colour augs
                hsv_h=0.0,
                hsv_s=0.0,
                hsv_v=0.0,
                auto_augment='',
                bgr=0.0,
                erasing=0.0,
                copy_paste=0.0,

                # Reproducibility
                rect=False,           # keep False so mosaic stays enabled
                label_smoothing=0.0,
                deterministic=True,
                cache=False
            )

            # Validate
            metrics = model.val(data=data_yaml, split="val", save_json=True, device=0)
            metrics_all.append(metrics)
            success_count += 1

            print(f"  [VAL] mAP@0.5-0.95: {metrics.box.map:.4f} "
                  f"| mAP@0.5: {metrics.box.map50:.4f} "
                  f"| mAP@0.75: {metrics.box.map75:.4f}")

            # Rename artifacts
            results_dir = os.path.join(OUTPUT_ROOT, run_name)

            old_csv = os.path.join(results_dir, "results.csv")
            new_csv = os.path.join(results_dir,
                                   f"results_{MODALITY}_{MODEL_TAG}_fold_{fold_index+1}_repeat_{rep+1}.csv")
            if os.path.exists(old_csv):
                os.rename(old_csv, new_csv)
                print("  [OK] Renamed results.csv ->", os.path.basename(new_csv))
            else:
                print("  [WARN] results.csv not found.")

            old_png = os.path.join(results_dir, "results.png")
            new_png = os.path.join(results_dir,
                                   f"results_{MODALITY}_{MODEL_TAG}_fold_{fold_index+1}_repeat_{rep+1}.png")
            if os.path.exists(old_png):
                os.rename(old_png, new_png)
                print("  [OK] Renamed results.png ->", os.path.basename(new_png))
            else:
                print("  [WARN] results.png not found.")

            # Append to summary CSV
            with open(summary_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    fold_index+1, rep+1, seed,
                    f"{metrics.box.map:.6f}",
                    f"{metrics.box.map50:.6f}",
                    f"{metrics.box.map75:.6f}",
                    results_dir
                ])

        except Exception as e:
            print("  [ERR] Error during run:", e)
            traceback.print_exc()

# =========================
# Summary
# =========================
print(f"\n[DONE] RT-DETR Cross-Validation finished.")
print(f"  Successful runs: {success_count}")

if metrics_all:
    avg_map50 = sum(m.box.map50 for m in metrics_all) / len(metrics_all)
    print(f"  Average mAP@0.5 across runs: {avg_map50:.4f}")
else:
    print("  No successful runs recorded.")

# print(f"\nOutputs saved to: {OUTPUT_ROOT}")
# print(f"Summary CSV: {summary_csv}")
