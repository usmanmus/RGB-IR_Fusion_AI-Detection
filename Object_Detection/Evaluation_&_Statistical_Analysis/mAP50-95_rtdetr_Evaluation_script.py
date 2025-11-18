# === mAP50-95 analysis (UNREGISTERED) — RT-DETR ===
import pandas as pd
import numpy as np
from scipy.stats import shapiro, f_oneway, kruskal, ttest_ind
import scikit_posthocs as sp
import itertools
import warnings
import re
import os

warnings.filterwarnings("ignore")

# === File paths ===
file_path  = r"C:\Users\HP\Desktop\Musa\2_rtdetr_unregistered_all.csv"   
output_dir = r"C:\Users\HP\Desktop\Musa"
os.makedirs(output_dir, exist_ok=True)

# === Helpers ===
def _norm(s: str) -> str:
    """Lowercase and remove all non-alphanumeric characters."""
    return re.sub(r'[^a-z0-9]+', '', str(s).strip().lower())

def find_column(columns, candidates):
    """Find a column by exact normalized match, else substring match, against candidate names."""
    cols_norm = [_norm(c) for c in columns]
    cand_norm = [_norm(c) for c in candidates]
    # exact match
    for i, c in enumerate(cols_norm):
        if c in cand_norm:
            return columns[i]
    # substring match
    for i, c in enumerate(cols_norm):
        for cand in cand_norm:
            if cand in c:
                return columns[i]
    return None

def normalize_modality_value(val: str) -> str:
    v = _norm(val)
    if v in {'pxiel', 'pxel'}:
        v = 'pixel'
    if v in {'pixel2', 'pixelv2', 'pixel02'}:
        return 'PIXEL2'
    if v in {'pixel1', 'pixelv1', 'pixel01'}:
        return 'PIXEL1'
    if v in {'pixel'}:
        return 'PIXEL2'
    if v in {'ir', 'thermal'}:
        return 'IR'
    if v in {'rgb', 'visible'}:
        return 'RGB'
    if v in {'feature', 'features', 'featurelevel', 'densefuse'}:
        return 'FEATURE'
    return str(val).strip().upper()

# === Load CSV (keep original headers for readability) ===
df = pd.read_csv(file_path)

# === Identify columns ===
modality_col = find_column(
    df.columns,
    candidates=['modality', 'image_modality', 'mode', 'domain', 'source', 'dataset_modality']
)
if modality_col is None:
    raise ValueError("Could not find a 'modality' column. Tried: modality, image_modality, mode, domain, source, dataset_modality.")

# mAP50-95 ONLY (not mAP50)
map5095_col = find_column(
    df.columns,
    candidates=[
        'metrics/mAP50-95(B)', 'mAP50-95', 'map50-95', 'map_50_95', 'map5095',
        'metrics/mAP', 'mAP'  # fallbacks if exported under generic 'mAP'
    ]
)
if map5095_col is None:
    raise ValueError("Could not find an mAP50-95 column. Tried variants like metrics/mAP50-95(B), mAP50-95, map50-95, metrics/mAP.")

# === Clean modalities and filter only RGB, IR, FEATURE, PIXEL2 ===
df['_MODALITY'] = df[modality_col].apply(normalize_modality_value)
allowed_modalities = ['RGB', 'IR', 'FEATURE', 'PIXEL2']  # exclude PIXEL1 explicitly
df = df[df['_MODALITY'].isin(allowed_modalities)].copy()

# Ensure metric column is numeric and drop NaNs
df[map5095_col] = pd.to_numeric(df[map5095_col], errors='coerce')
df = df.dropna(subset=[map5095_col])

# === Shapiro-Wilk Normality Test (per modality) ===
alpha = 0.05
order = ['RGB', 'IR', 'FEATURE', 'PIXEL2']
modalities = [m for m in order if m in set(df['_MODALITY'])]
normality_results = {}

print("\n--- Shapiro-Wilk Normality Test (mAP50-95) [RT-DETR • UNREGISTERED] ---")
for m in modalities:
    scores = df.loc[df['_MODALITY'] == m, map5095_col].values
    if len(scores) >= 3:
        stat, p = shapiro(scores)
        normality_results[m] = (stat, p)
        status = 'Normal' if p > alpha else 'Not normal'
        print(f"{m}: W={stat:.4f}, p={p:.6f} → {status}")
    else:
        normality_results[m] = (np.nan, np.nan)
        print(f"{m}: insufficient samples (<3) for Shapiro-Wilk")

# Save Shapiro results 
normal_df = pd.DataFrame([
    {
        'Modality': m,
        'W-Statistic': (round(stat, 6) if not np.isnan(stat) else np.nan),
        'p-value': (round(p, 6) if not np.isnan(p) else np.nan),
        'Normal (α=0.05)': (bool(p > alpha) if not np.isnan(p) else False)
    }
    for m, (stat, p) in normality_results.items()
])
normal_df.to_csv(os.path.join(output_dir, "2_mAP50-95_rtdetr_unregistered_shapiro_normality_results.csv"), index=False)

# === Global Test (ANOVA if all normal, else Kruskal-Wallis) ===
print("\n--- Global Statistical Test on mAP50-95 [RT-DETR • UNREGISTERED] ---")
grouped_data = [df.loc[df['_MODALITY'] == m, map5095_col].values for m in modalities]

valid_ps = [p for (_, p) in normality_results.values() if not np.isnan(p)]
all_normal = (len(valid_ps) == len(modalities)) and all(p > alpha for p in valid_ps)

if all_normal:
    test_name = "One-way ANOVA"
    stat, p_global = f_oneway(*grouped_data)
else:
    test_name = "Kruskal-Wallis H"
    stat, p_global = kruskal(*grouped_data)

print(f"{test_name}: statistic={stat:.6f}, p-value={p_global:.6f}")

with open(os.path.join(output_dir, "2_mAP50-95_rtdetr_unregistered_global_test_result.txt"), "w") as f:
    f.write(f"{test_name} Result (mAP50-95) [RT-DETR • UNREGISTERED]\n")
    f.write(f"Statistic = {stat:.6f}\n")
    f.write(f"p-value   = {p_global:.6f}\n")

# === Post-hoc Pairwise Comparisons (Bonferroni α = 0.05 / C(4,2)) ===
pairs = list(itertools.combinations(modalities, 2))
alpha_bonf = 0.05 / max(1, len(pairs))  # safeguard if modalities < 2

if p_global < alpha and len(pairs) > 0:
    print(f"\n--- Post-hoc Pairwise Comparisons [RT-DETR • UNREGISTERED] (Bonferroni-adjusted α = {alpha_bonf:.6f}) ---")
    posthoc_list = []

    if all_normal:
        for a, b in pairs:
            x = df.loc[df['_MODALITY'] == a, map5095_col].values
            y = df.loc[df['_MODALITY'] == b, map5095_col].values
            t_stat, p_val = ttest_ind(x, y, equal_var=False)  # Welch's t-test
            posthoc_list.append({
                'Comparison': f"{a} vs {b}",
                'Test': 'Welch t-test',
                'p-value': round(float(p_val), 6),
                f'Significant (α={alpha_bonf:.6f})': bool(p_val < alpha_bonf)
            })
            print(f"{a} vs {b}: t={t_stat:.4f}, p={p_val:.6f} → {'Significant' if p_val < alpha_bonf else 'Not significant'}")
    else:
        dunn = sp.posthoc_dunn(df, val_col=map5095_col, group_col='_MODALITY', p_adjust='bonferroni')
        dunn = dunn.reindex(index=modalities, columns=modalities)
        for a, b in pairs:
            p_val = float(dunn.loc[a, b])
            posthoc_list.append({
                'Comparison': f"{a} vs {b}",
                'Test': 'Dunn (Bonferroni)',
                'p-value': round(p_val, 6),
                f'Significant (α={alpha_bonf:.6f})': bool(p_val < alpha_bonf)
            })
            print(f"{a} vs {b}: Dunn p={p_val:.6f} → {'Significant' if p_val < alpha_bonf else 'Not significant'}")

    pd.DataFrame(posthoc_list).to_csv(
        os.path.join(output_dir, "2_mAP50-95_rtdetr_unregistered_posthoc_pairwise_results.csv"),
        index=False
    )
else:
    print("No significant global difference found; post-hoc testing skipped.")

# === Descriptive statistics per modality (mAP50-95) ===
desc = (df.groupby('_MODALITY')[map5095_col]
          .describe()
          .round(6)
          .rename_axis('Modality'))
desc.to_csv(os.path.join(output_dir, "2_mAP50-95_rtdetr_unregistered_descriptive_stats_per_modality.csv"))
