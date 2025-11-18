# These codes are based on the works of:
# J. Li, Q. Hu and M. Ai, "RIFT: Multi-Modal Image Matching Based on Radiation-Variation Insensitive Feature Transform," in IEEE Transactions on Image Processing, vol. 29, pp. 3296-3310, 2020, doi: 10.1109/TIP.2019.2959244.

# They should be cited as the original owners of these codes and their paper should be consulted if this code is referenced 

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
# Helpers
# -------------------------
def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def norm_to_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    mn, mx = float(np.min(img)), float(np.max(img))
    if mx <= mn:
        return np.zeros_like(img, dtype=np.uint8)
    out = (255.0 * (img - mn) / (mx - mn)).astype(np.uint8)
    return out

def gaussian_weights(h, w, sigma):
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h-1)/2.0, (w-1)/2.0
    g = np.exp(-((yy - cy)**2 + (xx - cx)**2) / (2*sigma*sigma))
    return g

# -------------------------
# Gabor bank (quadrature) to approximate log–Gabor phase-congruency
# -------------------------
def build_gabor_bank(H:int, W:int, Ns:int=4, No:int=6, lambd0:float=8.0, k:float=1.6,
                     sigma_ratio:float=0.56, gamma:float=0.5):
    """
    Returns lists: even_kernels[No][Ns], odd_kernels[No][Ns]
    even=cos phase, odd=sin phase; lambd0 base wavelength (px), scaled by k^s.
    """
    even, odd = [], []
    max_lambd = lambd0 * (k ** (Ns - 1))
    max_sigma = sigma_ratio * max_lambd
    ksize = int(max(31, 6 * max_sigma))
    if ksize % 2 == 0:
        ksize += 1

    for oi in range(No):
        theta = oi * (np.pi / No)
        e_row, o_row = [], []
        for si in range(Ns):
            lambd = lambd0 * (k ** si)
            sigma = sigma_ratio * lambd
            ke = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi=0, ktype=cv2.CV_32F)
            ko = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi=np.pi/2, ktype=cv2.CV_32F)
            ke = ke - np.mean(ke); s = np.sum(np.abs(ke)); ke = ke / (s + 1e-8)
            ko = ko - np.mean(ko); s = np.sum(np.abs(ko)); ko = ko / (s + 1e-8)
            e_row.append(ke)
            o_row.append(ko)
        even.append(e_row)
        odd.append(o_row)
    return even, odd

def gabor_pc_maps(gray: np.ndarray, even_k, odd_k):
    """
    For a single-channel image, compute orientation-wise amplitude Ao by summing
    sqrt(e^2+o^2) over Ns. Returns (Ao_list, MIM), where
    MIM is argmax orientation index per pixel.
    """
    H, W = gray.shape
    gray_f = gray.astype(np.float32)
    No = len(even_k)
    Ns = len(even_k[0])
    Ao_list = []
    for oi in range(No):
        A_sum = np.zeros((H, W), dtype=np.float32)
        for si in range(Ns):
            ke = even_k[oi][si]
            ko = odd_k[oi][si]
            re = cv2.filter2D(gray_f, -1, ke, borderType=cv2.BORDER_REFLECT)
            ro = cv2.filter2D(gray_f, -1, ko, borderType=cv2.BORDER_REFLECT)
            A = cv2.magnitude(re, ro)  # sqrt(re^2 + ro^2)
            A_sum += A
        Ao_list.append(A_sum)
    stack = np.stack(Ao_list, axis=-1)  # HxWxNo
    MIM = np.argmax(stack, axis=-1).astype(np.uint8)
    return Ao_list, MIM

def moment_maps_from_orientations(Ao_list: List[np.ndarray]):
    """
    Compute minimum (mψ) and maximum (Mψ) moment maps using Ao(θ) as proxy for PC(θ).
    """
    No = len(Ao_list)
    H, W = Ao_list[0].shape
    a = np.zeros((H,W), np.float32)
    b = np.zeros((H,W), np.float32)
    c = np.zeros((H,W), np.float32)
    for oi in range(No):
        theta = oi * (np.pi / No)
        co = np.cos(theta); si = np.sin(theta)
        P = Ao_list[oi].astype(np.float32)
        a += (P * co) ** 2
        b += 2.0 * (P * co) * (P * si)
        c += (P * si) ** 2
    disc = np.sqrt(np.maximum(0.0, b*b + (a - c)*(a - c)))
    Mpsi = 0.5 * (c + a + disc)
    mpsi = 0.5 * (c + a - disc)
    return mpsi, Mpsi

# -------------------------
# Keypoints and descriptors (MIM grid histograms)
# -------------------------
def detect_keypoints(mpsi: np.ndarray, Mpsi: np.ndarray, max_corners:int=800, fast_thresh:int=20):
    # Corners from mψ
    m_norm = norm_to_uint8(mpsi)
    corners = cv2.goodFeaturesToTrack(m_norm, maxCorners=max_corners, qualityLevel=0.01,
                                      minDistance=3, blockSize=3)
    corner_pts = []
    if corners is not None:
        corner_pts = [tuple(np.round(pt[0]).astype(int)) for pt in corners]

    # Edges via FAST on Mψ
    M_norm = norm_to_uint8(Mpsi)
    fast = cv2.FastFeatureDetector_create(threshold=fast_thresh, nonmaxSuppression=True)
    kps = fast.detect(M_norm, None)
    edge_pts = [ (int(kp.pt[0]), int(kp.pt[1])) for kp in kps ]

    # Merge & deduplicate lightly
    pts = corner_pts + edge_pts
    if not pts:
        return []
    seen = set(); out = []
    for (x,y) in pts:
        key = (x//2, y//2)
        if key not in seen:
            seen.add(key)
            out.append((x,y))
    return out

def extract_mim_descriptors(MIM: np.ndarray, pts: List[Tuple[int,int]], No:int, J:int=73):
    """
    Build 6x6xNo histograms per keypoint in a JxJ window (Gaussian weighted).
    Returns (descs, valid_pts).
    """
    H, W = MIM.shape
    half = J//2
    g = gaussian_weights(J, J, sigma=J/2.0).astype(np.float32)
    cell_h = J // 6
    cell_w = J // 6
    descs = []
    kept = []
    for (x,y) in pts:
        x0, x1 = x - half, x + half
        y0, y1 = y - half, y + half
        if x0 < 0 or y0 < 0 or x1 >= W or y1 >= H:
            continue
        patch = MIM[y0:y1+1, x0:x1+1]  # size JxJ (J odd)
        if patch.shape[0] != J or patch.shape[1] != J:
            continue
        feat = []
        for gy in range(6):
            for gx in range(6):
                ys = gy*cell_h; xs = gx*cell_w
                cell = patch[ys:ys+cell_h, xs:xs+cell_w]
                gw = g[ys:ys+cell_h, xs:xs+cell_w]
                hist = np.zeros((No,), np.float32)
                for oi in range(No):
                    mask = (cell == oi)
                    if mask.any():
                        hist[oi] = float(np.sum(gw[mask]))
                n = np.linalg.norm(hist) + 1e-8
                hist = hist / n
                feat.append(hist)
        feat = np.concatenate(feat, axis=0)
        feat = feat / (np.linalg.norm(feat) + 1e-8)
        descs.append(feat.astype(np.float32))
        kept.append((x,y))
    if not descs:
        return np.zeros((0, 6*6*No), np.float32), np.zeros((0,2), np.int32)
    return np.vstack(descs), np.array(kept, dtype=np.int32)

def circshift_bins(vec: np.ndarray, No:int, shift:int) -> np.ndarray:
    """Circularly shift the No-bin ring inside each of the 36 cells by 'shift'."""
    out = vec.copy()
    stride = No
    total_cells = 36
    for c in range(total_cells):
        start = c*stride
        out[start:start+stride] = np.roll(out[start:start+stride], shift)
    return out

def match_mim_descriptors(descA: np.ndarray, descB: np.ndarray, No:int, ratio:float=0.8, max_matches:int=2000):
    """
    For each desc in A, find best match in B under any cyclic shift of No bins per cell.
    Lowe-style ratio test between best and second-best.
    Returns list of (idxA, idxB, best_shift).
    """
    if descA.shape[0]==0 or descB.shape[0]==0:
        return []
    matches = []
    # Precompute No shifted versions of B for speed
    B_shifts = [ np.apply_along_axis(lambda v: circshift_bins(v, No, s), 1, descB) for s in range(No) ]
    for i, da in enumerate(descA):
        best = (1e9, -1, -1)
        second = 1e9
        for j in range(descB.shape[0]):
            dists = [ np.linalg.norm(da - B_shifts[s][j]) for s in range(No) ]
            smin = int(np.argmin(dists))
            dmin = float(dists[smin])
            if dmin < best[0]:
                second = best[0]
                best = (dmin, j, smin)
            elif dmin < second:
                second = dmin
        if best[0] < 1e9 and second < 1e9 and best[0] < ratio * second:
            matches.append( (i, best[1], best[2]) )
        if len(matches) >= max_matches:
            break
    return matches

# -------------------------
# RIFT pipeline per pair
# -------------------------
def rift_register(rgb_img: np.ndarray, ir_img: np.ndarray,
                  Ns:int=4, No:int=6, J:int=73,
                  max_corners:int=800, fast_thresh:int=20):
    """
    Returns (warped_rgb_bgr, overlay_bgr, status_str)
    """
    H, W = ir_img.shape[:2]
    rgb_resized = cv2.resize(rgb_img, (W, H), interpolation=cv2.INTER_LINEAR)
    ir_gray  = to_gray(ir_img)
    rgb_gray = to_gray(rgb_resized)
    ir_proc  = norm_to_uint8(ir_gray)
    rgb_proc = norm_to_uint8(rgb_gray)

    # Build Gabor bank once per size
    even_k, odd_k = build_gabor_bank(H, W, Ns=Ns, No=No)

    # Orientation-wise amplitudes and MIMs
    Ao_ir,  MIM_ir  = gabor_pc_maps(ir_proc,  even_k, odd_k)
    Ao_rg,  MIM_rg  = gabor_pc_maps(rgb_proc, even_k, odd_k)

    # Moment maps
    mpsi_ir, Mpsi_ir = moment_maps_from_orientations(Ao_ir)
    mpsi_rg, Mpsi_rg = moment_maps_from_orientations(Ao_rg)

    # Detect keypoints and build descriptors
    kps_ir = detect_keypoints(mpsi_ir, Mpsi_ir, max_corners=max_corners, fast_thresh=fast_thresh)
    kps_rg = detect_keypoints(mpsi_rg, Mpsi_rg, max_corners=max_corners, fast_thresh=fast_thresh)
    desc_ir, pts_ir = extract_mim_descriptors(MIM_ir, kps_ir, No=No, J=J)
    desc_rg, pts_rg = extract_mim_descriptors(MIM_rg, kps_rg, No=No, J=J)

    if desc_ir.shape[0] == 0 or desc_rg.shape[0] == 0:
        return rgb_resized, None, "FAIL: no descriptors"

    matches = match_mim_descriptors(desc_rg, desc_ir, No=No, ratio=0.8, max_matches=3000)
    if len(matches) < 8:
        return rgb_resized, None, f"FAIL: too few matches ({len(matches)})"

    # Build correspondence arrays
    src = []
    dst = []
    for (iA, iB, _sh) in matches:
        xA, yA = pts_rg[iA]
        xB, yB = pts_ir[iB]
        src.append([xA, yA])
        dst.append([xB, yB])
    src = np.array(src, np.float32)
    dst = np.array(dst, np.float32)

    # Estimate transform: affine first, homography fallback
    M_aff, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                                             maxIters=5000, confidence=0.99, refineIters=10)
    if M_aff is not None:
        warped = cv2.warpAffine(rgb_resized, M_aff, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        status = f"OK: affine inliers={int(inl.sum()) if inl is not None else 'NA'} matches={len(matches)}"
    else:
        H_h, inl = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                                      maxIters=5000, confidence=0.99)
        if H_h is None:
            return rgb_resized, None, "FAIL: RANSAC could not find a model"
        warped = cv2.warpPerspective(rgb_resized, H_h, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        status = f"OK: homography inliers={int(inl.sum()) if inl is not None else 'NA'} matches={len(matches)}"

    # Edge overlay for QC (IR red, warped RGB green)
    e_ir = cv2.Canny(ir_proc, 100, 200)
    e_rg = cv2.Canny(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 100, 200)
    overlay = np.zeros((H, W, 3), dtype=np.uint8)
    overlay[...,2] = e_ir
    overlay[...,1] = e_rg

    return warped, overlay, status

# -------------------------
# Main driver
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="RIFT-style registration (RGB->IR) using Gabor-based PC, MIM descriptors, rotation-invariant matching.")
    parser.add_argument("--rgb_dir", type=str, default=r"C:\Users\HP\Desktop\Musa\RGB_unregistered", help="Path to RGB images")
    parser.add_argument("--ir_dir",  type=str, default=r"C:\Users\HP\Desktop\Musa\IR_unregistered",  help="Path to IR images")
    parser.add_argument("--Ns", type=int, default=4, help="Number of scales for Gabor bank (paper uses 4)")
    parser.add_argument("--No", type=int, default=6, help="Number of orientations (paper uses 6)")
    parser.add_argument("--J",  type=int, default=73, help="Descriptor window size (odd; ~72 in paper)")
    parser.add_argument("--max_corners", type=int, default=800, help="Max corners for goodFeaturesToTrack")
    parser.add_argument("--fast_thresh",  type=int, default=20, help="FAST threshold on edge map")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of pairs to process (0=all)")
    try:
        from argparse import BooleanOptionalAction
        parser.add_argument("--save-inputs", action=BooleanOptionalAction, default=True,
                            help="Save originals and processed inputs (default: True)")
    except Exception:
        parser.add_argument("--save-inputs", action="store_true", help="Save originals and processed inputs")
    args = parser.parse_args()

    rgb_dir = Path(args.rgb_dir)
    ir_dir  = Path(args.ir_dir)
    if not rgb_dir.exists() or not ir_dir.exists():
        raise SystemExit(f"[ERROR] Check paths. RGB: {rgb_dir}  IR: {ir_dir}")

    pairs = match_pairs(rgb_dir, ir_dir)
    if not pairs:
        raise SystemExit("[ERROR] No matching basenames found between RGB and IR folders. Ensure filenames match (basename only).")
    if args.limit > 0:
        pairs = pairs[:args.limit]

    # Output dirs (under parent of RGB folder)
    base_out = rgb_dir.parent
    out_rift_warp  = base_out / "aligned_RIFT" / "warped"
    out_rift_ovl   = base_out / "aligned_RIFT" / "overlays"
    in_ir_orig   = base_out / "inputs" / "ir_original"
    in_ir_8bit   = base_out / "inputs" / "ir_8bit"
    in_rgb_orig  = base_out / "inputs" / "rgb_original"
    in_rgb_resz  = base_out / "inputs" / "rgb_resized"
    for d in [out_rift_warp, out_rift_ovl, in_ir_orig, in_ir_8bit, in_rgb_orig, in_rgb_resz]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Found {len(pairs)} matching pairs.")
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
                shutil.copy2(ir_path, in_ir_orig / ir_path.name)
            except Exception as e:
                print(f"[WARN] Could not copy originals: {e}")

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

        # Run RIFT-style pipeline
        warped, overlay, status = rift_register(rgb, ir_disp, Ns=args.Ns, No=args.No, J=args.J,
                                                max_corners=args.max_corners, fast_thresh=args.fast_thresh)

        if overlay is None:
            cv2.imwrite(str(out_rift_warp / f"{rgb_path.stem}_FAILED.png"), rgb_resized_preview)
            print(f"[RIFT] {idx:04d}/{len(pairs)} FAILED -> {rgb_path.stem} :: {status}")
        else:
            cv2.imwrite(str(out_rift_warp / f"{rgb_path.stem}.png"), warped)
            cv2.imwrite(str(out_rift_ovl  / f"{rgb_path.stem}_overlay.png"), overlay)
            print(f"[RIFT] {idx:04d}/{len(pairs)} OK -> {rgb_path.stem} :: {status}")

    print("[DONE] RIFT-style registration complete.")
    print("      - Inputs (if saved): inputs/ir_original, inputs/ir_8bit, inputs/rgb_original, inputs/rgb_resized")
    print("      - RIFT outputs:      aligned_RIFT/warped, aligned_RIFT/overlays")

if __name__ == "__main__":
    main()
