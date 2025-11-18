import os
import pandas as pd

# === Base path ===
base_dir = r"C:\Users\HP\Desktop\Musa"

# === Modality-specific folders and filenames ===
modalities = {
    'RGB': {
        'folder': 'rgb_yolo_training_output',
        'filename': lambda f, r: f"results_rgb_fold_{f}_repeat_{r}.csv"
    },
    'IR': {
        'folder': 'ir_yolo_training_output',
        'filename': lambda f, r: f"results_ir_fold_{f}_repeat_{r}.csv"
    },
    'FEATURE': {
        'folder': '2_feature_yolo_training_output',
        'filename': lambda f, r: f"results_2_feature_fold_{f}_repeat_{r}.csv"
    },
    'PIXEL1': {
        'folder': '2_pixel1_yolo_training_output',
        'filename': lambda f, r: f"results_2_pixel1_fold_{f}_repeat_{r}.csv"
    },
    'PIXEL2': {
        'folder': '2_pixel2_yolo_training_output',
        'filename': lambda f, r: f"results_2_pixel2_fold_{f}_repeat_{r}.csv"
    },
}

# === Collect all final metrics from last epoch ===
all_metrics = []

# === Loop through modalities, folds, repeats ===
for modality, config in modalities.items():
    for fold in range(1, 6):
        for repeat in range(1, 11):
            subfolder = f"fold_{fold}_repeat_{repeat}"
            filename = config['filename'](fold, repeat)
            filepath = os.path.join(base_dir, config['folder'], subfolder, filename)

            if os.path.exists(filepath):
                try:
                    df = pd.read_csv(filepath)
                    df.columns = df.columns.str.strip()  # Clean any trailing spaces
                    last_row = df.iloc[-1].to_dict()

                    # Add tracking info
                    last_row.update({
                        "Modality": modality,
                        "Fold": fold,
                        "Repeat": repeat
                    })

                    all_metrics.append(last_row)

                except Exception as e:
                    print(f" Error reading {filepath}: {e}")
            else:
                print(f" File not found: {filepath}")

# === Save to combined CSV ===
output_df = pd.DataFrame(all_metrics)
output_path = os.path.join(base_dir, "2_YOLO_ALL_final_epoch_metrics.csv")
output_df.to_csv(output_path, index=False)

print(f"\n YOLO final epoch metrics extracted and saved to:\n{output_path}")
