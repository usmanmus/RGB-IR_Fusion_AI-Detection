# === This code was modified and used for also RGB, PL, and IR ===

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

from pathlib import Path
from glob import glob
import yaml

# ================== Toggle ==================
USE_CLASS_WEIGHTING = True  # False = original behavior without oversampling

# === Paths and Configs ===
SERVER_WORKSPACE_ROOT = "/workspace"
BASE_DATA_DIR_ON_SERVER = os.path.join(SERVER_WORKSPACE_ROOT, "2_FEATURE_CrossVal_Folds")
YOLO_MODEL_PATH_ON_SERVER = os.path.join(SERVER_WORKSPACE_ROOT, "yolo11l.pt")
BASE_OUTPUT_DIR_ON_SERVER = os.path.join(SERVER_WORKSPACE_ROOT, "2_feature_yolo_training_output")
MODALITY = "2_feature"

# NOTE: folder names have an underscore: 2_FEATURE_1 ... 2_FEATURE_5
feature_folders = [f"2_FEATURE_{i+1}" for i in range(5)]
num_repeats = 10
CLASS_NAMES = ['active pig', 'resting pig', 'excreting pig']
NUM_CLASSES = len(CLASS_NAMES)

# ---- class-aware sampling weights (IDs must match your labels) ----
CLASS_ID_RESTING = 1      # 'resting pig'
CLASS_ID_EXCRETING = 2    # 'excreting pig'
WEIGHT_RESTING = 2        # duplicate ×2
WEIGHT_EXCRETING = 5      # duplicate ×5

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# === Load repeat-level seeds from file ===
SEED_FILE = os.path.join(SERVER_WORKSPACE_ROOT, "ten_repeat_seeds.json")
if not os.path.exists(SEED_FILE):
    raise FileNotFoundError(f"Seed file not found at: {SEED_FILE}")
with open(SEED_FILE, "r") as f:
    repeat_seeds = json.load(f)

if len(repeat_seeds) < num_repeats:
    raise ValueError(f"Seed file only contains {len(repeat_seeds)} seeds but {num_repeats} repeats are required.")

print(f"Loaded {num_repeats} repeat-level seeds: {repeat_seeds}")

# ---------------------- YAML + sampling helpers ----------------------
def _read_lines(p: str) -> list[str]:
    with open(p, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]

def _write_lines(p: str, lines: list[str]) -> None:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(ln + "\n")

def _load_yaml(p: str) -> dict:
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _dump_yaml(p: str, data: dict) -> None:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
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

def _image_contains_any(lbl_path: str, class_ids: set[int]) -> bool:
    if not os.path.exists(lbl_path):
        return False
    try:
        with open(lbl_path, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                cid = int(ln.split()[0])
                if cid in class_ids:
                    return True
    except Exception:
        return False
    return False

def build_sampled_train_list(original_yaml_path: str, run_dir: str) -> str:
    """
    Reads the fold YAML, merges all 'train' sources, oversamples:
      resting×2, excreting×5 (max if both present), writes train_sampled.txt,
    and returns its path.
    """
    cfg = _load_yaml(original_yaml_path)
    train_src = cfg.get("train")
    if train_src is None:
        raise ValueError(f"'train' not found in {original_yaml_path}")

    ydir = _yaml_dir(original_yaml_path)

    # Prefer YAML 'path', but fall back safely to the YAML directory if it's invalid
    base_root = cfg.get("path", ydir)
    if not os.path.isdir(base_root):
        base_root = ydir
    base_root = _to_abs(base_root, ydir)

    imgs = _gather_train_image_paths(train_src, base_root)
    if not imgs:
        raise RuntimeError(
            f"No train images resolved from {train_src} (base_root={base_root}). "
            f"Check YAML 'path' and train entries."
        )

    sampled = []
    for img in imgs:
        lbl = _label_path_for_image(img)
        has_rest = _image_contains_any(lbl, {CLASS_ID_RESTING})
        has_excr = _image_contains_any(lbl, {CLASS_ID_EXCRETING})
        w = 1
        if has_rest:
            w = max(w, WEIGHT_RESTING)
        if has_excr:
            w = max(w, WEIGHT_EXCRETING)
        sampled.extend([img] * int(w))

    out_txt = os.path.join(run_dir, "train_sampled.txt")
    _write_lines(out_txt, sampled)
    return out_txt

def write_temp_yaml_with_train(original_yaml_path: str, new_train_txt: str, run_dir: str) -> str:
    """Clone YAML but replace 'train' with the sampled list file; fix bad 'path' if needed so val/test resolve."""
    cfg = _load_yaml(original_yaml_path)
    cfg["train"] = new_train_txt

    # Repair 'path' if it's missing/invalid so val/test (relative) still resolve
    ydir = _yaml_dir(original_yaml_path)
    path_val = cfg.get("path", ydir)
    if not os.path.isdir(path_val):
        cfg["path"] = ydir

    tmp_yaml = os.path.join(run_dir, "data_sampled.yaml")
    _dump_yaml(tmp_yaml, cfg)
    return tmp_yaml

# === Cross-Validation Loop ===
print(f"\nStarting YOLO Cross-Validation Training on Server")
print(f"Folds: {len(feature_folders)}, Repeats per Fold: {num_repeats}")
print(f"Data Folder: {BASE_DATA_DIR_ON_SERVER}")
print(f"Model Path: {YOLO_MODEL_PATH_ON_SERVER}\n")

all_validation_metrics_per_run = []
total_successful_runs = 0

for i in range(len(feature_folders)):
    validation_folder_name = feature_folders[i]
    training_folders = [folder for folder in feature_folders if folder != validation_folder_name]

    print(f"\nFold {i+1}/{len(feature_folders)}")
    print(f"    Validation Set: {validation_folder_name}")
    print(f"    Training Sets : {', '.join(training_folders)}")

    # Prefer a per-fold YAML if present; fallback to root data_fold{i}.yaml
    fold_dir = os.path.join(BASE_DATA_DIR_ON_SERVER, validation_folder_name)
    yaml_in_fold = os.path.join(fold_dir, "data.yaml")
    yaml_in_root = os.path.join(BASE_DATA_DIR_ON_SERVER, f"data_fold{i}.yaml")

    if os.path.exists(yaml_in_fold):
        data_yaml_for_current_fold = yaml_in_fold
    elif os.path.exists(yaml_in_root):
        data_yaml_for_current_fold = yaml_in_root
    else:
        print(f"Skipping fold {i+1}: no YAML at {yaml_in_fold} or {yaml_in_root}")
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
            # ---------- class-aware oversampling ----------
            run_dir = os.path.join(BASE_OUTPUT_DIR_ON_SERVER, run_name)
            os.makedirs(run_dir, exist_ok=True)

            if USE_CLASS_WEIGHTING:
                sampled_train_txt = build_sampled_train_list(
                    original_yaml_path=data_yaml_for_current_fold,
                    run_dir=run_dir
                )
                temp_yaml_for_run = write_temp_yaml_with_train(
                    original_yaml_path=data_yaml_for_current_fold,
                    new_train_txt=sampled_train_txt,
                    run_dir=run_dir
                )
                data_for_this_run = temp_yaml_for_run
                print(f"     Class-weighted sampling ON -> {sampled_train_txt}")
            else:
                data_for_this_run = data_yaml_for_current_fold
                print(f"     Class-weighted sampling OFF")

            # ===================== Train =====================
            train_results = model.train(
                data=data_for_this_run,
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
                data=data_for_this_run,   # val from YAML remain untouched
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

print(f"\nAll training outputs saved to: {BASE_OUTPUT_DIR_ON_SERVER}")
