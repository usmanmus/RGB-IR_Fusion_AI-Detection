import os
import pandas as pd

# === Base directory where all RT-DETR modality folders are ===
base_dir = r"C:\Users\HP\Desktop\Musa"

# === Subfolders and subfolder prefixes per modality ===
modalities = {
    'RGB': {'folder': 'rgb_rtdetr_training_output', 'prefix': ''},
    'IR': {'folder': 'ir_rtdetr_training_output', 'prefix': 'ir_'},
    'FEATURE': {'folder': '2_feature_rtdetr_training_output', 'prefix': '2feature_'},
    'PIXEL1': {'folder': '2_pixel1_rtdetr_training_output', 'prefix': '2pixel1_'},
    'PIXEL2': {'folder': '2_pixel2_rtdetr_training_output', 'prefix': '2pixel2_'}
}

# === Collect all metrics ===
all_metrics = []

# === Loop over each modality, fold, and repeat ===
for modality, props in modalities.items():
    folder = props['folder']
    prefix = props['prefix']

    for fold in range(1, 6):  
        for repeat in range(1, 11):  

            if modality == 'RGB':
                subfolder = f"rtdetrL_fold{fold}_rep{repeat}"
                filename = f"results_rtdetrL_rtdetrL_fold{fold}_rep{repeat}.csv"
            else:
                subfolder = f"rtdetrL_{prefix}fold{fold}_rep{repeat}"
                filename = f"results_rtdetrL_rtdetrL_{prefix}fold{fold}_rep{repeat}.csv"

            filepath = os.path.join(base_dir, folder, subfolder, filename)

            if os.path.exists(filepath):
                try:
                    df = pd.read_csv(filepath)
                    df.columns = df.columns.str.strip()
                    last_row = df.iloc[-1].to_dict()

                    # Add context info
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

# === Save to CSV ===
output_df = pd.DataFrame(all_metrics)
output_path = os.path.join(base_dir, "2_rtdetr_all_final_epoch_metrics.csv")
output_df.to_csv(output_path, index=False)

print(f"\n RT-DETR final epoch metrics extracted and saved to:\n{output_path}")
