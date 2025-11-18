import os
import csv
import math
import cv2
import numpy as np

# =========================
# Paths
# =========================
# Registered sources (for Pixel-Level)
rgb_reg_dir = r"C:\Users\HP\Desktop\Musa\raft2\rgb"
ir_reg_dir  = r"C:\Users\HP\Desktop\Musa\raft2\ir"

# Unregistered sources (for Feature-Level)
rgb_unreg_dir = r"C:\Users\HP\Desktop\Musa\RGB_unregistered"
ir_unreg_dir  = r"C:\Users\HP\Desktop\Musa\IR_unregistered"

# Fused outputs
pixel_fused_dir   = r"C:\Users\HP\Desktop\Musa\raft2\hsv2_fused"          # Pixel-Level
feature_fused_dir = r"C:\Users\HP\Desktop\Musa\densefuse_unregistered"    # Feature-Level

# Pairs CSV with columns: rgb_base, ir_base
pair_csv = r"C:\Users\HP\Desktop\Musa\fixed_image_pairs.csv"

# Output CSVs
out_dir = r"C:\Users\HP\Desktop\Musa"
registered_detailed_csv   = os.path.join(out_dir, "fusion_registered_detailed.csv")
registered_summary_csv    = os.path.join(out_dir, "fusion_registered_summary.csv")
unregistered_detailed_csv = os.path.join(out_dir, "fusion_unregistered_detailed.csv")
unregistered_summary_csv  = os.path.join(out_dir, "fusion_unregistered_summary.csv")

# =========================
# Utilities
# =========================
def to_grayscale(img):
    """Return a single-channel grayscale image (float32) without clipping."""
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    return gray.astype(np.float32)

def to_uint8(gray):
    """Normalize any bit depth grayscale to [0,255] uint8 (stable for TIFF IR)."""
    if gray is None:
        return None
    g = gray.astype(np.float32)
    g_min, g_max = float(np.min(g)), float(np.max(g))
    if g_max > g_min:
        g = (g - g_min) / (g_max - g_min)
    else:
        g = np.zeros_like(g, dtype=np.float32)
    g = (g * 255.0).clip(0, 255).astype(np.uint8)
    return g

def calculate_entropy(image):
    gray = to_uint8(to_grayscale(image))
    if gray is None:
        return np.nan
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return np.nan
    p = hist / total
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(p * np.log2(p)))

def calculate_std(image):
    gray = to_grayscale(image)
    if gray is None:
        return np.nan
    return float(np.std(gray))

def calculate_avg_gradient(image):
    gray = to_grayscale(image)
    if gray is None:
        return np.nan
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(grad_x, grad_y)
    return float(np.mean(mag))

def calculate_mutual_information(img1, img2):
    g1 = to_uint8(to_grayscale(img1))
    g2 = to_uint8(to_grayscale(img2))
    if g1 is None or g2 is None:
        return np.nan
    if g1.shape != g2.shape:
        g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]), interpolation=cv2.INTER_AREA)

    h_joint = np.histogram2d(g1.ravel(), g2.ravel(), bins=256, range=[[0, 256], [0, 256]])[0]
    total = h_joint.sum()
    if total <= 0:
        return np.nan

    p_joint = h_joint / total
    p1 = p_joint.sum(axis=1, keepdims=True)  # (256,1)
    p2 = p_joint.sum(axis=0, keepdims=True)  # (1,256)
    denom = p1 @ p2                           # (256,256)
    nz = p_joint > 0
    mi = np.sum(p_joint[nz] * np.log2(p_joint[nz] / (denom[nz] + 1e-12)))
    return float(mi)

def load_pair_list(csv_path):
    pairs = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if 'rgb_base' in row and 'ir_base' in row:
                pairs.append((row['rgb_base'].strip(), row['ir_base'].strip()))
            elif 'ir_base' in row and 'rgb_base' in row:
                pairs.append((row['rgb_base'].strip(), row['ir_base'].strip()))
            else:
                raise ValueError("CSV must have columns: rgb_base, ir_base")
    return pairs

def safe_imread(path, flags):
    return cv2.imread(path, flags)

def metric_row(image_pair, method, entropy, std, grad, mi_ir, mi_rgb, nmi):
    total_mi = (mi_ir if np.isfinite(mi_ir) else 0.0) + (mi_rgb if np.isfinite(mi_rgb) else 0.0)
    return {
        "Image Pair": image_pair,
        "Method": method,
        "Entropy": float(entropy),
        "STD": float(std),
        "AvgGradient": float(grad),
        "MI_IR": float(mi_ir),
        "MI_RGB": float(mi_rgb),
        "Total_MI": float(total_mi),
        "NMI": float(nmi) if np.isfinite(nmi) else np.nan,
    }

def summarize_rows(rows, method_name):
    metrics = ["Entropy", "STD", "AvgGradient", "MI_IR", "MI_RGB", "Total_MI", "NMI"]
    out = {"Method": method_name}
    for m in metrics:
        vals = np.array([r[m] for r in rows if np.isfinite(r[m])], dtype=float)
        if vals.size == 0:
            out[f"{m}_Mean"] = np.nan
            out[f"{m}_SD"]   = np.nan
            out[f"{m}_Min"]  = np.nan
            out[f"{m}_Max"]  = np.nan
        else:
            out[f"{m}_Mean"] = float(np.mean(vals))
            out[f"{m}_SD"]   = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            out[f"{m}_Min"]  = float(np.min(vals))
            out[f"{m}_Max"]  = float(np.max(vals))
    return out

def write_detailed_csv(path, rows):
    fieldnames = ["Image Pair","Method","Entropy","STD","AvgGradient","MI_IR","MI_RGB","Total_MI","NMI"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

def write_summary_csv(path, summary_rows):
    metrics = ["Entropy","STD","AvgGradient","MI_IR","MI_RGB","Total_MI","NMI"]
    fieldnames = ["Method"]
    for m in metrics:
        fieldnames += [f"{m}_Mean", f"{m}_SD", f"{m}_Min", f"{m}_Max"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)

# =========================
# Main evaluation
# =========================
def evaluate():
    try:
        pairs = load_pair_list(pair_csv)
    except Exception as e:
        print(f"Failed to read pairs CSV: {e}")
        return

    detailed_rows_registered = []   # Pixel-Level 
    detailed_rows_unregistered = [] # Feature-Level 

    # ---- Pixel-Level ----
    for rgb_base, ir_base in pairs:
        rgb_path = os.path.join(rgb_reg_dir, f"{rgb_base}.tiff")
        ir_path  = os.path.join(ir_reg_dir,  f"{ir_base}.tiff")
        pl_path  = os.path.join(pixel_fused_dir, f"{rgb_base}.tiff")

        rgb = safe_imread(rgb_path, cv2.IMREAD_COLOR)
        ir  = safe_imread(ir_path,  cv2.IMREAD_UNCHANGED)   # keep native bit depth
        pl  = safe_imread(pl_path,  cv2.IMREAD_COLOR)

        if any(x is None for x in [rgb, ir, pl]):
            print(f"[Pixel-Level] Missing file(s) — skipping: RGB={rgb_path}, IR={ir_path}, PL={pl_path}")
            continue

        # Resize RGB  (handles RGB > IR too)
        if ir.ndim == 3:  # safety: if IR is weirdly 3-channel, pick gray
            ir = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
        h, w = ir.shape
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        if pl.shape[:2] != (h, w):
            pl = cv2.resize(pl, (w, h), interpolation=cv2.INTER_AREA)

        # NMI denominator from sources
        H_rgb = calculate_entropy(rgb)
        H_ir  = calculate_entropy(ir)
        denom = (H_rgb + H_ir) if np.isfinite(H_rgb) and np.isfinite(H_ir) and (H_rgb + H_ir) > 0 else np.nan

        ent   = calculate_entropy(pl)
        sd    = calculate_std(pl)
        ag    = calculate_avg_gradient(pl)
        mi_ir  = calculate_mutual_information(ir, pl)
        mi_rgb = calculate_mutual_information(rgb, pl)
        total_mi = (mi_ir if np.isfinite(mi_ir) else 0.0) + (mi_rgb if np.isfinite(mi_rgb) else 0.0)
        nmi = (total_mi / denom) if np.isfinite(denom) else np.nan

        detailed_rows_registered.append(
            metric_row(f"{rgb_base}/{ir_base}", "Pixel-Level", ent, sd, ag, mi_ir, mi_rgb, nmi)
        )

    # ---- Feature-Level ----
    for rgb_base, ir_base in pairs:
        rgb_path = os.path.join(rgb_unreg_dir, f"{rgb_base}.tiff")
        ir_path  = os.path.join(ir_unreg_dir,  f"{ir_base}.tiff")
        fl_path  = os.path.join(feature_fused_dir, f"{rgb_base}.tiff")

        rgb = safe_imread(rgb_path, cv2.IMREAD_COLOR)
        ir  = safe_imread(ir_path,  cv2.IMREAD_UNCHANGED)   # keep native bit depth
        fl  = safe_imread(fl_path,  cv2.IMREAD_COLOR)

        if any(x is None for x in [rgb, ir, fl]):
            print(f"[Feature-Level] Missing file(s) — skipping: RGB={rgb_path}, IR={ir_path}, FL={fl_path}")
            continue

        if ir.ndim == 3:
            ir = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
        h, w = ir.shape
        # Important: RGB is larger in unregistered (downscale to IR size)
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        if fl.shape[:2] != (h, w):
            fl = cv2.resize(fl, (w, h), interpolation=cv2.INTER_AREA)

        H_rgb = calculate_entropy(rgb)
        H_ir  = calculate_entropy(ir)
        denom = (H_rgb + H_ir) if np.isfinite(H_rgb) and np.isfinite(H_ir) and (H_rgb + H_ir) > 0 else np.nan

        ent   = calculate_entropy(fl)
        sd    = calculate_std(fl)
        ag    = calculate_avg_gradient(fl)
        mi_ir  = calculate_mutual_information(ir, fl)
        mi_rgb = calculate_mutual_information(rgb, fl)
        total_mi = (mi_ir if np.isfinite(mi_ir) else 0.0) + (mi_rgb if np.isfinite(mi_rgb) else 0.0)
        nmi = (total_mi / denom) if np.isfinite(denom) else np.nan

        detailed_rows_unregistered.append(
            metric_row(f"{rgb_base}/{ir_base}", "Feature-Level", ent, sd, ag, mi_ir, mi_rgb, nmi)
        )

    # ---- Write detailed CSVs ----
    if detailed_rows_registered:
        write_detailed_csv(registered_detailed_csv, detailed_rows_registered)
        print(f"Saved: {registered_detailed_csv}")
    else:
        print("No Pixel-Level rows computed.")

    if detailed_rows_unregistered:
        write_detailed_csv(unregistered_detailed_csv, detailed_rows_unregistered)
        print(f"Saved: {unregistered_detailed_csv}")
    else:
        print("No Feature-Level rows computed.")

    # ---- Summaries (mean, SD, min, max) ----
    if detailed_rows_registered:
        reg_summary = [summarize_rows([r for r in detailed_rows_registered if r["Method"]=="Pixel-Level"], "Pixel-Level")]
        write_summary_csv(registered_summary_csv, reg_summary)
        print(f"Saved: {registered_summary_csv}")

    if detailed_rows_unregistered:
        unreg_summary = [summarize_rows([r for r in detailed_rows_unregistered if r["Method"]=="Feature-Level"], "Feature-Level")]
        write_summary_csv(unregistered_summary_csv, unreg_summary)
        print(f"Saved: {unregistered_summary_csv}")

if __name__ == "__main__":
    evaluate()
