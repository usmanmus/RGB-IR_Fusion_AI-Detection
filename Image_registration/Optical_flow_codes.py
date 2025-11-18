
import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

# -------------------------
# Utility: discover matching pairs by basename
# -------------------------
VALID_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

def list_images(folder: Path) -> Dict[str, Path]:
    files = {}
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in VALID_EXTS:
            files[p.stem] = p
    return files

def match_pairs(rgb_dir: Path, ir_dir: Path) -> List[Tuple[Path, Path]]:
    rgb_map = list_images(rgb_dir)
    ir_map  = list_images(ir_dir)
    common = sorted(set(rgb_map.keys()) & set(ir_map.keys()))
    return [(rgb_map[k], ir_map[k]) for k in common]

# -------------------------
# Preprocessing helpers
# -------------------------
def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def clahe_norm(gray: np.ndarray) -> np.ndarray:
    # Modest contrast normalisation to help cross-modality tracking
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(gray)

# -------------------------
# Edge-overlay visualisation (IR edges in red, RGB edges in green, overlap => yellow)
# -------------------------
def edge_overlay(ir_gray: np.ndarray, rgb_warped: np.ndarray, out_size: Tuple[int, int]) -> np.ndarray:
    H, W = out_size
    warped_gray = to_gray(rgb_warped)
    e_ir = cv2.Canny(ir_gray, 100, 200)
    e_rg = cv2.Canny(warped_gray, 100, 200)
    overlay = np.zeros((H, W, 3), dtype=np.uint8)
    overlay[..., 2] = e_ir      # red channel (OpenCV uses BGR indexing: 2 = R)
    overlay[..., 1] = e_rg      # green channel
    return overlay

# -------------------------
# Lucas–Kanade registration (sparse flow -> robust affine/homography)
# -------------------------
def register_lk(rgb_img: np.ndarray, ir_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Resize RGB to IR size (warp target is IR frame)
    H, W = ir_img.shape[:2]
    rgb_resized = cv2.resize(rgb_img, (W, H), interpolation=cv2.INTER_LINEAR)

    rgb_gray = clahe_norm(to_gray(rgb_resized))
    ir_gray  = clahe_norm(to_gray(ir_img))

    # Detect corners in RGB
    pts0 = cv2.goodFeaturesToTrack(rgb_gray, maxCorners=2000, qualityLevel=0.01,
                                   minDistance=3, blockSize=3, useHarrisDetector=False)
    if pts0 is None or len(pts0) < 8:
        return rgb_resized, None  # insufficient features

    # Track to IR
    pts1, st, _ = cv2.calcOpticalFlowPyrLK(rgb_gray, ir_gray, pts0, None,
                                           winSize=(21,21), maxLevel=3,
                                           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    if pts1 is None:
        return rgb_resized, None

    # Backward check
    pts0_back, st_back, _ = cv2.calcOpticalFlowPyrLK(ir_gray, rgb_gray, pts1, None,
                                                     winSize=(21,21), maxLevel=3,
                                                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    if pts0_back is None:
        return rgb_resized, None

    d = np.linalg.norm(pts0 - pts0_back, axis=2).reshape(-1)
    ok = (st.reshape(-1) == 1) & (st_back.reshape(-1) == 1) & (d < 1.0)
    src = pts0.reshape(-1,2)[ok]
    dst = pts1.reshape(-1,2)[ok]

    if src.shape[0] < 8:
        return rgb_resized, None

    # Estimate transform: affine partial first, then homography fallback
    M_aff, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                                           maxIters=5000, confidence=0.99, refineIters=10)
    if M_aff is not None:
        warped = cv2.warpAffine(rgb_resized, M_aff, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return warped, ir_gray

    H_h, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                                maxIters=5000, confidence=0.99)
    if H_h is not None:
        warped = cv2.warpPerspective(rgb_resized, H_h, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return warped, ir_gray

    return rgb_resized, None

# -------------------------
# Farnebäck dense flow registration
# -------------------------
def register_farneback(rgb_img: np.ndarray, ir_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    H, W = ir_img.shape[:2]
    rgb_resized = cv2.resize(rgb_img, (W, H), interpolation=cv2.INTER_LINEAR)

    rgb_gray = clahe_norm(to_gray(rgb_resized))
    ir_gray  = clahe_norm(to_gray(ir_img))

    flow = cv2.calcOpticalFlowFarneback(rgb_gray, ir_gray,
                                        None,         # initial flow
                                        pyr_scale=0.5,
                                        levels=5,
                                        winsize=25,
                                        iterations=3,
                                        poly_n=7,
                                        poly_sigma=1.5,
                                        flags=0)

    grid_x, grid_y = np.meshgrid(np.arange(W), np.arange(H))
    map_x = (grid_x + flow[...,0]).astype(np.float32)
    map_y = (grid_y + flow[...,1]).astype(np.float32)

    warped = cv2.remap(rgb_resized, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped, ir_gray

# -------------------------
# Main driver
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Register RGB->IR via Lucas–Kanade and/or Farnebäck; save warps, overlays, and inputs.")
    parser.add_argument("--rgb_dir", type=str, default=r"C:\Users\HP\Desktop\Musa\RGB_unregistered", help="Path to RGB images")
    parser.add_argument("--ir_dir",  type=str, default=r"C:\Users\HP\Desktop\Musa\IR_unregistered",  help="Path to IR images")
    parser.add_argument("--method",  type=str, choices=["lk", "farneback", "both"], default="both", help="Which method to run")
    try:
        # Requires Python 3.9+: gives --save-inputs / --no-save-inputs
        from argparse import BooleanOptionalAction
        parser.add_argument("--save-inputs", action=BooleanOptionalAction, default=True,
                            help="Save original IR/RGB, 8-bit IR preview, and resized RGB (default: True).")
    except Exception:
        # Fallback: only --save-inputs to enable
        parser.add_argument("--save-inputs", action="store_true", help="Save original IR/RGB and previews (fallback flag).")
    args = parser.parse_args()

    rgb_dir = Path(args.rgb_dir)
    ir_dir  = Path(args.ir_dir)

    if not rgb_dir.exists() or not ir_dir.exists():
        raise SystemExit(f"[ERROR] Check paths. RGB: {rgb_dir}  IR: {ir_dir}")

    pairs = match_pairs(rgb_dir, ir_dir)
    if not pairs:
        raise SystemExit("[ERROR] No matching basenames found between RGB and IR folders. Ensure filenames match (basename only).")

    # Output dirs (under parent of RGB folder)
    base_out = rgb_dir.parent
    out_lk_warp  = base_out / "aligned_LK" / "warped"
    out_lk_ovl   = base_out / "aligned_LK" / "overlays"
    out_fb_warp  = base_out / "aligned_Farneback" / "warped"
    out_fb_ovl   = base_out / "aligned_Farneback" / "overlays"

    in_ir_orig   = base_out / "inputs" / "ir_original"
    in_ir_8bit   = base_out / "inputs" / "ir_8bit"
    in_rgb_orig  = base_out / "inputs" / "rgb_original"
    in_rgb_resz  = base_out / "inputs" / "rgb_resized"

    for d in [out_lk_warp, out_lk_ovl, out_fb_warp, out_fb_ovl, in_ir_orig, in_ir_8bit, in_rgb_orig, in_rgb_resz]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Found {len(pairs)} matching pairs.")
    print(f"[INFO] Methods to run: {args.method}")
    print(f"[INFO] Save inputs: {args.save_inputs}")

    for idx, (rgb_path, ir_path) in enumerate(pairs, 1):
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        ir  = cv2.imread(str(ir_path),  cv2.IMREAD_UNCHANGED)
        if rgb is None or ir is None:
            print(f"[WARN] Skipping (cannot read): {rgb_path.name}, {ir_path.name}")
            continue

        # Save exact originals (if requested)
        if args.save_inputs:
            try:
                shutil.copy2(rgb_path, in_rgb_orig / rgb_path.name)
            except Exception as e:
                print(f"[WARN] Could not copy RGB original: {e}")
            try:
                shutil.copy2(ir_path, in_ir_orig / ir_path.name)
            except Exception as e:
                print(f"[WARN] Could not copy IR original: {e}")

        # Prepare IR display/processing (8-bit) and a resized RGB preview
        if ir.dtype != np.uint8:
            ir_disp = cv2.normalize(ir, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        else:
            ir_disp = ir

        H, W = ir_disp.shape[:2]
        rgb_resized_preview = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)

        if args.save_inputs:
            cv2.imwrite(str(in_ir_8bit / f"{ir_path.stem}.png"), ir_disp)
            cv2.imwrite(str(in_rgb_resz / f"{rgb_path.stem}.png"), rgb_resized_preview)

        # ---- Lucas–Kanade ----
        if args.method in ("lk", "both"):
            warped_lk, ir_gray_lk = register_lk(rgb, ir_disp)
            if ir_gray_lk is not None:
                ovl = edge_overlay(ir_gray_lk, warped_lk, (H, W))
                cv2.imwrite(str(out_lk_warp / f"{rgb_path.stem}.png"), warped_lk)
                cv2.imwrite(str(out_lk_ovl  / f"{rgb_path.stem}_overlay.png"), ovl)
                print(f"[LK] {idx:04d}/{len(pairs)} OK -> {rgb_path.stem}")
            else:
                cv2.imwrite(str(out_lk_warp / f"{rgb_path.stem}_FAILED.png"), rgb_resized_preview)
                print(f"[LK] {idx:04d}/{len(pairs)} FAILED (insufficient correspondences) -> {rgb_path.stem}")

        # ---- Farnebäck ----
        if args.method in ("farneback", "both"):
            warped_fb, ir_gray_fb = register_farneback(rgb, ir_disp)
            ovl = edge_overlay(ir_gray_fb, warped_fb, (H, W))
            cv2.imwrite(str(out_fb_warp / f"{rgb_path.stem}.png"), warped_fb)
            cv2.imwrite(str(out_fb_ovl  / f"{rgb_path.stem}_overlay.png"), ovl)
            print(f"[FB] {idx:04d}/{len(pairs)} OK -> {rgb_path.stem}")

    print("[DONE] Registration complete.")
    print("      - Inputs (if saved): inputs/ir_original, inputs/ir_8bit, inputs/rgb_original, inputs/rgb_resized")
    print("      - Lucas–Kanade outputs: aligned_LK/warped, aligned_LK/overlays")
    print("      - Farnebäck outputs:    aligned_Farneback/warped, aligned_Farneback/overlays")


if __name__ == "__main__":
    main()
