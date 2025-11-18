import os
import shutil
import random
from pathlib import Path
import yaml
from typing import List, Tuple, Dict

# ============== CONFIGURATION ==============
RAW_IMAGES_DIR = Path(r"C:\Users\HP\Desktop\Musa\RGB_new")
RAW_LABELS_DIR = Path(r"C:\Users\HP\Desktop\Musa\RGB_new\labels")

# Base directory where the RGB1-RGB5 folders will be created
CROSS_VAL_BASE_DIR = Path(r"C:\Users\HP\Desktop\Musa\RGB_CrossVal_Folds")

CLASS_NAMES = ['active pig', 'resting pig', 'excreting pig']  # ids: 0, 1, 2
NUM_CLASSES = len(CLASS_NAMES)

# Number of cross-validation folds
NUM_FOLDS = 5

# Image extension used in your dataset
IMAGE_EXT = ".tiff"

# Reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)


# ============== LABEL PARSING HELPERS ==============
def label_contains_class(label_path: Path, target_class_id: int) -> bool:
    """Return True if the YOLO .txt label file contains at least one object of target_class_id."""
    if not label_path.exists():
        return False
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                cid = int(line.split()[0])
                if cid == target_class_id:
                    return True
    except Exception:
        # If malformed, treat as not containing the class
        return False
    return False


def categorize_pairs(
    image_label_pairs: List[Tuple[Path, Path]]
) -> Dict[str, List[Tuple[Path, Path]]]:
    """
    Split pairs into four buckets:
      - both: contains BOTH class 1 (resting) and class 2 (excreting)
      - resting_only: contains class 1 but not class 2
      - excreting_only: contains class 2 but not class 1
      - neither: contains neither class 1 nor class 2 (e.g., only class 0)
    """
    both, resting_only, excreting_only, neither = [], [], [], []
    for img, lbl in image_label_pairs:
        has_rest = label_contains_class(lbl, 1)
        has_excr = label_contains_class(lbl, 2)
        if has_rest and has_excr:
            both.append((img, lbl))
        elif has_rest:
            resting_only.append((img, lbl))
        elif has_excr:
            excreting_only.append((img, lbl))
        else:
            neither.append((img, lbl))
    return {
        "both": both,
        "resting_only": resting_only,
        "excreting_only": excreting_only,
        "neither": neither,
    }


# ============== STRATIFIED SPLIT ==============
def stratified_folds_with_min_presence(
    pairs: List[Tuple[Path, Path]],
    num_folds: int
) -> List[List[Tuple[Path, Path]]]:
    """
    Create folds such that (if possible) each fold has at least one 'resting' and one 'excreting' image.
    Strategy:
      1) Categorize into both / resting_only / excreting_only / neither.
      2) For each fold:
         - Prefer assign one 'both'; else assign one 'resting_only' and one 'excreting_only'.
      3) Distribute remaining across folds to balance sizes.
    """
    buckets = categorize_pairs(pairs)
    both = buckets["both"]
    rest_only = buckets["resting_only"]
    excr_only = buckets["excreting_only"]
    neither = buckets["neither"]

    # Shuffle each bucket to avoid bias
    for b in (both, rest_only, excr_only, neither):
        random.shuffle(b)

    folds: List[List[Tuple[Path, Path]]] = [[] for _ in range(num_folds)]

    # Track which folds have satisfied constraints
    satisfied = [False] * num_folds

    # Pass A: try to satisfy each fold with one 'both'
    for i in range(num_folds):
        if both:
            folds[i].append(both.pop())
            satisfied[i] = True

    # Pass B: for any still-unsatisfied fold, try to assign one resting_only and one excreting_only
    for i in range(num_folds):
        if satisfied[i]:
            continue
        # Need one resting and one excreting
        took = False
        if rest_only:
            folds[i].append(rest_only.pop())
            took = True
        if excr_only:
            folds[i].append(excr_only.pop())
            took = True
        # Check if actually satisfied (we need both types)
        has_rest = any(label_contains_class(lbl, 1) for _, lbl in folds[i])
        has_excr = any(label_contains_class(lbl, 2) for _, lbl in folds[i])
        satisfied[i] = has_rest and has_excr

    # If any fold is still unsatisfied, try to use remaining 'both'
    for i in range(num_folds):
        if not satisfied[i] and both:
            folds[i].append(both.pop())
            # Re-check satisfaction
            has_rest = any(label_contains_class(lbl, 1) for _, lbl in folds[i])
            has_excr = any(label_contains_class(lbl, 2) for _, lbl in folds[i])
            satisfied[i] = has_rest and has_excr

    # Report if constraint could not be fully satisfied
    if not all(satisfied):
        missing = [idx + 1 for idx, ok in enumerate(satisfied) if not ok]
        print(
            f"WARNING: Could not guarantee both 'resting' and 'excreting' "
            f"in folds: {missing}. Proceeding best-effort. "
            f"(Available buckets — both:{len(both)}, rest_only:{len(rest_only)}, excr_only:{len(excr_only)})"
        )

    # Create a pool of remaining items and distribute to balance fold sizes
    remaining = both + rest_only + excr_only + neither
    random.shuffle(remaining)

    # Greedy round-robin to the currently smallest fold
    for item in remaining:
        # pick fold index with minimal size
        min_len = min(len(f) for f in folds)
        candidates = [idx for idx, f in enumerate(folds) if len(f) == min_len]
        target = random.choice(candidates)
        folds[target].append(item)

    return folds


# ============== ORIGINAL PIPELINE WITH STRATIFIED SPLIT ==============
def organize_dataset_into_folds_by_image_count(
    raw_images_dir: Path,
    raw_labels_dir: Path,
    cross_val_base_dir: Path,
    num_folds: int
):
    """
    Organizes the raw image and label files into N folds, attempting to ensure each fold
    has at least one 'resting' and one 'excreting' image (if dataset allows).
    Each fold will have 'images' and 'labels' subdirectories.
    """
    cross_val_base_dir.mkdir(parents=True, exist_ok=True)
    print(f"Creating cross-validation folds in: {cross_val_base_dir}")

    # Collect image-label pairs
    image_files = sorted(list(raw_images_dir.glob(f"*{IMAGE_EXT}")))
    data_pairs: List[Tuple[Path, Path]] = []
    for img_path in image_files:
        lbl_path = raw_labels_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            data_pairs.append((img_path, lbl_path))
        else:
            print(f"Warning: No label file found for {img_path.name}. Skipping this image.")

    if not data_pairs:
        print("No image-label pairs found. Check your input directories and extensions.")
        return

    # Build stratified folds
    folds = stratified_folds_with_min_presence(data_pairs, num_folds)

    # Create directories and copy files for each fold
    for i in range(num_folds):
        fold_name = f"RGB{i+1}"
        fold_path = cross_val_base_dir / fold_name
        fold_images_path = fold_path / "images"
        fold_labels_path = fold_path / "labels"

        if fold_path.exists():
            shutil.rmtree(fold_path)
        fold_images_path.mkdir(parents=True, exist_ok=False)
        fold_labels_path.mkdir(exist_ok=False)
        print(f"Created directory structure for {fold_name}: {fold_path}")

        for img_src, label_src in folds[i]:
            shutil.copy(img_src, fold_images_path / img_src.name)
            shutil.copy(label_src, fold_labels_path / label_src.name)

        # Small sanity summary per fold
        has_rest = any(label_contains_class((fold_labels_path / f"{p.stem}.txt"), 1) for p, _ in folds[i])
        has_excr = any(label_contains_class((fold_labels_path / f"{p.stem}.txt"), 2) for p, _ in folds[i])
        print(f"Copied {len(folds[i])} pairs to {fold_name} | "
              f"resting_present={has_rest} excreting_present={has_excr}")

    print("\nDataset organization into folds complete!")


def create_all_fold_data_yamls(base_dir: Path, class_names, num_classes, num_folds: int):
    """
    Dynamically creates a data.yaml file for each cross-validation fold configuration.
    Paths are relative to '/workspace/RGB_CrossVal_Folds' on the server.
    """
    print("\nGenerating data.yaml files for each cross-validation scenario")

    rgb_folder_names = [f"RGB{k+1}" for k in range(num_folds)]

    for i in range(num_folds):
        validation_folder_name = rgb_folder_names[i]
        training_folder_names = [folder for folder in rgb_folder_names if folder != validation_folder_name]

        train_image_dirs = [f"{folder}/images" for folder in training_folder_names]
        val_image_dir = f"{validation_folder_name}/images"

        data_config = {
            'path': '/workspace/RGB_CrossVal_Folds',
            'train': train_image_dirs,
            'val': val_image_dir,
            'nc': num_classes,
            'names': class_names
        }

        data_yaml_filename = f"data_fold{i}.yaml"
        data_yaml_path = base_dir / data_yaml_filename

        with open(data_yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)

        print(f"Generated data.yaml for fold {i+1} (val set: {validation_folder_name}): {data_yaml_path}")

    print("\nAll data.yaml files generated successfully!")


# --- Main Script Execution ---
if __name__ == "__main__":
    print("--- Starting Dataset Organization ---")
    organize_dataset_into_folds_by_image_count(RAW_IMAGES_DIR, RAW_LABELS_DIR, CROSS_VAL_BASE_DIR, NUM_FOLDS)

    print("\n--- Generating data.yaml files for server-side training ---")
    create_all_fold_data_yamls(CROSS_VAL_BASE_DIR, CLASS_NAMES, NUM_CLASSES, NUM_FOLDS)

    print("\nData preparation complete on your local machine!")
    print(f"Your dataset is organized in: {CROSS_VAL_BASE_DIR}")
    print("This directory now contains your RGB1–RGB5 folders and the necessary data_foldX.yaml files.")
    print("\nExample of data.yaml content on the server (e.g., /workspace/RGB_CrossVal_Folds/data_fold0.yaml):")
    print("```yaml")
    print("names:")
    print("  - active pig")
    print("  - resting pig")
    print("  - excreting pig")
    print("nc: 3")
    print("path: /workspace/RGB_CrossVal_Folds")
    print("train:")
    print("  - RGB2/images")
    print("  - RGB3/images")
    print("  - RGB4/images")
    print("  - RGB5/images")
    print("val: RGB1/images")
    print("```")
