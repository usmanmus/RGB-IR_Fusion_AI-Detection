# === This code was modified and used for also RGB, PL, and IR ===

import os

# --- Server Config (single-GPU / no DDP) ---
os.environ["RANK"] = "-1"
os.environ["WORLD_SIZE"] = "1"
os.environ["LOCAL_RANK"] = "-1"

import json
import traceback
from pathlib import Path
from glob import glob
import yaml
import random
import numpy as np
import torch
from ultralytics import RTDETR

# ================== Toggle ==================
USE_CLASS_WEIGHTING = True  # False (original behavior)

# === Paths and Constants ===
SERVER_ROOT = "/workspace"
DATA_DIR = os.path.join(SERVER_ROOT, "2_FEATURE_CrossVal_Folds")
MODEL_PATH = os.path.join(SERVER_ROOT, "rtdetr-l.pt")
OUTPUT_ROOT = os.path.join(SERVER_ROOT, "2_feature_rtdetr_training_output")
SEED_FILE = os.path.join(SERVER_ROOT, "ten_repeat_seeds.json")
MODALITY = "2_feature"

# NOTE: folder names have an underscore: 2_FEATURE_1 ... 2_FEATURE_5
feature_folds = [f"2_FEATURE_{i+1}" for i in range(5)]
num_repeats = 10
CLASS_NAMES = ['active pig', 'resting pig', 'excreting pig']  # ids 0,1,2

# Class-aware sampling weights: resting≈2×, excreting≈5×
CLASS_ID_RESTING = 1
CLASS_ID_EXCRETING = 2
WEIGHT_RESTING = 2
WEIGHT_EXCRETING = 5

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# ----------------------- Small I/O helpers -----------------------
def _read_lines(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]

def _write_lines(path: str, lines: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(f"{ln}\n")

def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _dump_yaml(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

def _yaml_dir(p: str) -> str:
    return os.path.dirname(os.path.abspath(p))

def _to_abs(path_like: str, base: str) -> str:
    return path_like if os.path.isabs(path_like) else os.path.normpath(os.path.join(base, path_like))

def _gather_train_image_paths(train_source, base_root: str) -> list[str]:
    """
    Accept string/.txt/dir OR list/tuple of them; resolve relatives vs base_root.
    """
    def _one(src: str) -> list[str]:
        s = _to_abs(str(src), base_root)
        if os.path.isdir(s):
            out = []
            for ext in IMG_EXTS:
                out.extend(glob(os.path.join(s, "**", f"*{ext}"), recursive=True))
            return sorted(out)
        if os.path.isfile(s) and s.lower().endswith(".txt"):
            imgs = []
            for line in _read_lines(s):
                lp = _to_abs(line, base_root)
                if os.path.isfile(lp) and Path(lp).suffix.lower() in IMG_EXTS:
                    imgs.append(os.path.abspath(lp))
            return imgs
        raise ValueError(f"Unsupported 'train' source in YAML: {src}")
    if isinstance(train_source, (list, tuple)):
        acc = []
        for src in train_source:
            acc.extend(_one(src))
        return sorted(set(acc))  # de-dup
    return _one(train_source)

def _label_path_for_image(img_path: str) -> str:
    """images/.../foo.jpg -> labels/.../foo.txt"""
    p = Path(img_path)
    parts = list(p.parts)
    if "images" in parts:
        i = parts.index("images")
        parts[i] = "labels"
        return str(Path(*parts).with_suffix(".txt"))
    return str(p.with_suffix(".txt"))

def _image_contains_classes(label_file: str, class_ids: set[int]) -> bool:
    if not os.path.exists(label_file):
        return False
    try:
        with open(label_file, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                cid = int(ln.split()[0])
                if cid in class_ids:
                    return True
        return False
    except Exception:
        return False

def build_sampled_train_list(original_yaml_path: str, run_dir: str) -> str:
    """
    Reads the original data.yaml, merges/expands 'train', and creates a sampled train.txt
    with weights: resting=2x, excreting=5x (max applies if both present).
    Returns the path to the new train.txt.
    """
    cfg = _load_yaml(original_yaml_path)
    train_source = cfg.get("train", None)
    if train_source is None:
        raise ValueError(f"'train' key not found in {original_yaml_path}")

    ydir = _yaml_dir(original_yaml_path)

    # Prefer YAML 'path', but fall back safely to the YAML directory if it's invalid
    base_root = cfg.get("path", ydir)
    if not os.path.isdir(base_root):
        base_root = ydir
    base_root = _to_abs(base_root, ydir)

    train_images = _gather_train_image_paths(train_source, base_root)
    if not train_images:
        raise RuntimeError(
            f"No training images found from 'train' in {original_yaml_path}. "
            f"Resolved against: {base_root}"
        )

    sampled = []
    for img in train_images:
        lbl = _label_path_for_image(img)
        has_excreting = _image_contains_classes(lbl, {CLASS_ID_EXCRETING})
        has_resting = _image_contains_classes(lbl, {CLASS_ID_RESTING})

        weight = 1
        if has_resting:
            weight = max(weight, WEIGHT_RESTING)
        if has_excreting:
            weight = max(weight, WEIGHT_EXCRETING)

        sampled.extend([img] * int(weight))

    out_txt = os.path.join(run_dir, "train_sampled.txt")
    _write_lines(out_txt, sampled)
    return out_txt

def write_temp_yaml_with_train(original_yaml_path: str, new_train_list_txt: str, run_dir: str) -> str:
    """
    Writes a temporary YAML for this run that points 'train' to the sampled list,
    keeping all other keys identical. Repairs 'path' if invalid so val/test resolve.
    """
    cfg = _load_yaml(original_yaml_path)
    cfg["train"] = new_train_list_txt

    ydir = _yaml_dir(original_yaml_path)
    path_val = cfg.get("path", ydir)
    if not os.path.isdir(path_val):
        cfg["path"] = ydir

    temp_yaml = os.path.join(run_dir, "data_sampled.yaml")
    _dump_yaml(temp_yaml, cfg)
    return temp_yaml

# === Load repeat-level seeds ===
if not os.path.exists(SEED_FILE):
    raise FileNotFoundError(f"Missing seeds: {SEED_FILE}")
with open(SEED_FILE, "r") as f:
    repeat_seeds = json.load(f)

if len(repeat_seeds) < num_repeats:
    raise ValueError(f"Seed file contains {len(repeat_seeds)} seeds, but {num_repeats} required.")

print(f"\nStarting RT-DETR-L Cross-Validation (Modality: {MODALITY})")
print(f"Folds: {len(feature_folds)}, Repeats per Fold: {num_repeats}")
print(f"Data Dir: {DATA_DIR}")
print(f"Model: {MODEL_PATH}")
print(f"Output: {OUTPUT_ROOT}\n")

metrics_all = []
success_count = 0

# === Main Training Loop ===
for fold_idx, val_fold in enumerate(feature_folds):
    # Prefer per-fold YAML if you have it; fallback to root data_fold{idx}.yaml
    yaml_in_fold = os.path.join(DATA_DIR, val_fold, "data.yaml")
    yaml_in_root = os.path.join(DATA_DIR, f"data_fold{fold_idx}.yaml")

    if os.path.exists(yaml_in_fold):
        data_yaml = yaml_in_fold
    elif os.path.exists(yaml_in_root):
        data_yaml = yaml_in_root
    else:
        print(f"Skipping fold {fold_idx+1}: no YAML at {yaml_in_fold} or {yaml_in_root}")
        continue

    for rep in range(num_repeats):
        seed = repeat_seeds[rep]
        run_name = f"rtdetrL_{MODALITY}_fold{fold_idx+1}_rep{rep+1}"
        run_dir = os.path.join(OUTPUT_ROOT, run_name)
        os.makedirs(run_dir, exist_ok=True)

        print(f"\n--- Run: {run_name} | Seed: {seed} ---")

        # Deterministic setup
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

        # Load model
        try:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
            model = RTDETR(MODEL_PATH)
            print("  RT-DETR-L model loaded.")
        except Exception as e:
            print("  Model load error:", e)
            traceback.print_exc()
            continue

        try:
            # --- Build sampled train list and temp YAML (if enabled) ---
            if USE_CLASS_WEIGHTING:
                sampled_train_txt = build_sampled_train_list(
                    original_yaml_path=data_yaml,
                    run_dir=run_dir
                )
                temp_yaml_for_run = write_temp_yaml_with_train(
                    original_yaml_path=data_yaml,
                    new_train_list_txt=sampled_train_txt,
                    run_dir=run_dir
                )
                data_for_this_run = temp_yaml_for_run
                print(f"  Class-weighted sampling ON -> {sampled_train_txt}")
            else:
                data_for_this_run = data_yaml
                print(f"  Class-weighted sampling OFF")

            # --- Train with modality-safe augmentations ---
            model.train(
                data=data_for_this_run,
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

                # Safe geometric augmentations
                degrees=10.0,
                translate=0.10,
                scale=0.50,
                shear=5.0,
                perspective=0.0005,  # conservative perspective for transformer
                fliplr=0.50,
                flipud=0.20,
                mosaic=1.0,
                cutmix=0.20,
                mixup=0.20,

                # Colour/irrelevant augmentations OFF for modality fairness
                hsv_h=0.0,
                hsv_s=0.0,
                hsv_v=0.0,
                auto_augment='',
                bgr=0.0,
                erasing=0.0,
                copy_paste=0.0,

                # Determinism
                rect=True,
                label_smoothing=0.0,
                deterministic=True,
                cache=False
            )

            # --- Validate (same split) ---
            metrics = model.val(
                data=data_for_this_run,
                split="val",
                save_json=True,
                device=0
            )
            metrics_all.append(metrics)
            success_count += 1

            print(f"  Completed: {run_name}")
            print(f"    mAP@0.5-0.95: {metrics.box.map:.4f}")
            print(f"    mAP@0.5:      {metrics.box.map50:.4f}")
            print(f"    mAP@0.75:     {metrics.box.map75:.4f}")

            # --- Rename results.csv ---
            results_dir = os.path.join(OUTPUT_ROOT, run_name)
            old_csv = os.path.join(results_dir, "results.csv")
            new_csv = os.path.join(results_dir, f"results_rtdetrL_{MODALITY}_fold{fold_idx+1}_rep{rep+1}.csv")
            if os.path.exists(old_csv):
                os.rename(old_csv, new_csv)
                print("  Renamed results.csv ->", os.path.basename(new_csv))
            else:
                print("  Warning: results.csv not found.")

            # --- Rename results.png ---
            old_png = os.path.join(results_dir, "results.png")
            new_png = os.path.join(results_dir, f"results_rtdetrL_{MODALITY}_fold{fold_idx+1}_rep{rep+1}.png")
            if os.path.exists(old_png):
                os.rename(old_png, new_png)
                print("  Renamed results.png ->", os.path.basename(new_png))
            else:
                print("  Warning: results.png not found.")

        except Exception as e:
            print("  Error during run:", e)
            traceback.print_exc()

# === Summary ===
print(f"\nAll runs finished. Successful runs: {success_count}")
if metrics_all:
    avg_map50 = sum(m.box.map50 for m in metrics_all) / len(metrics_all)
    print(f"Average mAP@0.5 across runs: {avg_map50:.4f}")
else:
    print("No successful runs recorded.")
print(f"Outputs saved to: {OUTPUT_ROOT}")
