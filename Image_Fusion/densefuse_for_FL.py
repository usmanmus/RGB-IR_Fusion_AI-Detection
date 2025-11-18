# These codes are based on the original works of H. Li, X. J. Wu, “DenseFuse: A Fusion Approach to Infrared and Visible Images,” IEEE Trans. Image Process., vol. 28, no. 5, pp. 2614–2623, May 2019.
# Please consult their paper or github is you need to make reference

### get model.py from https://github.com/shuangxu96/densefuse_pytorch/blob/master/densefuse_net.py and also the model weights
import os
import sys
import cv2
import torch
import numpy as np
import pandas as pd
from torchvision import transforms
import torch.nn.functional as F

# === Model pieces ===
from model import Encoder, Decoder  # assumes 1-channel in/out 

# =========================
# Configuration
# =========================
rgb_dir    = "/workspace/RGB_unregistered"          # <- INPUT: unregistered RGB
ir_dir     = "/workspace/IR_unregistered"           # <- INPUT: unregistered IR (target size)
pair_csv   = "/workspace/fixed_image_pairs.csv"     # <- CSV with columns: rgb_base, ir_base
output_dir = "/workspace/densefuse_unregistered"    # <- OUTPUT: fused (IR resolution)
model_path = "/workspace/model_weight.pkl"          # <- DenseFuse-style weights containing encoder/decoder

# Create output dir if not exists
os.makedirs(output_dir, exist_ok=True)

# Print run configuration
print("[RUN]")
print("  script   :", os.path.abspath(sys.argv[0]))
print("  device   :", "cuda" if torch.cuda.is_available() else "cpu")
print("[CFG]")
print("  RGB dir  :", rgb_dir)
print("  IR dir   :", ir_dir)
print("  CSV      :", pair_csv)
print("  Weights  :", model_path)
print("  OUTPUT   :", output_dir)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Model: load encoder/decoder weights safely
# =========================
encoder = Encoder().to(device)
decoder = Decoder().to(device)
encoder.eval()
decoder.eval()

def _extract_state(d):
    """Extract encoder/decoder weights from various checkpoint layouts."""
    if isinstance(d, dict):
        if "state_dict" in d and isinstance(d["state_dict"], dict):
            sd = d["state_dict"]
        elif "weight" in d and isinstance(d["weight"], dict):
            sd = d["weight"]
        else:
            sd = d
    else:
        sd = d

    enc, dec = {}, {}
    for k, v in sd.items():
        ks = k
        if ks.startswith("module."):
            ks = ks[len("module."):]
        if ks.startswith("encoder."):
            enc[ks[len("encoder."):]] = v
        elif ks.startswith("decoder."):
            dec[ks[len("decoder."):]] = v
        else:
            if "enc" in ks and "." in ks:
                enc[ks.split('.', 1)[1]] = v
            elif "dec" in ks and "." in ks:
                dec[ks.split('.', 1)[1]] = v
    return enc, dec

# Load weights
ckpt = torch.load(model_path, map_location=device)
enc_sd, dec_sd = _extract_state(ckpt)
encoder.load_state_dict(enc_sd, strict=False)
decoder.load_state_dict(dec_sd, strict=False)

# =========================
# IO helpers
# =========================
to_tensor = transforms.ToTensor()

def find_tiff_path(base, directory):
    """Only allow .tiff or .tif files, ignore .json and others."""
    for ext in [".tiff", ".tif"]:
        p = os.path.join(directory, f"{base}{ext}")
        if os.path.isfile(p):
            return p
    return None

def imwrite_tiff(path, img):
    """Save TIFF with compression if available."""
    try:
        ok = cv2.imwrite(path, img, [cv2.IMWRITE_TIFF_COMPRESSION, 1])
    except Exception:
        ok = cv2.imwrite(path, img)
    return ok

# =========================
# Fusion (feature-level, L1 strategy, NO mask for unregistered data)
# =========================
@torch.no_grad()
def fuse_features(rgb_channel_u8, ir_gray_u8):
    rgb_tensor = to_tensor((rgb_channel_u8 / 255.0).astype(np.float32)).unsqueeze(0).to(device)
    ir_tensor  = to_tensor((ir_gray_u8    / 255.0).astype(np.float32)).unsqueeze(0).to(device)

    feat_rgb = encoder(rgb_tensor)
    feat_ir  = encoder(ir_tensor)

    C_rgb = torch.sum(torch.abs(feat_rgb), dim=1, keepdim=True)
    C_ir  = torch.sum(torch.abs(feat_ir),  dim=1, keepdim=True)

    C_hat_rgb = F.avg_pool2d(C_rgb, kernel_size=3, stride=1, padding=1)
    C_hat_ir  = F.avg_pool2d(C_ir,  kernel_size=3, stride=1, padding=1)

    total = C_hat_rgb + C_hat_ir
    total = torch.where(total == 0, torch.tensor(1e-6, device=device), total)
    w_rgb = C_hat_rgb / total
    w_ir  = C_hat_ir  / total

    fused_feat = w_rgb * feat_rgb + w_ir * feat_ir
    fused_img  = decoder(fused_feat).squeeze().float().cpu().numpy()
    return np.clip(fused_img * 255.0, 0, 255).astype(np.uint8)

# =========================
# Run over CSV pairs
# =========================
def main():
    if not os.path.isfile(pair_csv):
        raise FileNotFoundError(f"CSV not found: {pair_csv}")

    pairs_df = pd.read_csv(pair_csv)
    required_cols = {"rgb_base", "ir_base"}
    if not required_cols.issubset(set(pairs_df.columns)):
        raise ValueError(f"CSV must contain: {required_cols}. Got: {list(pairs_df.columns)}")

    for _, row in pairs_df.iterrows():
        rgb_base = str(row["rgb_base"])
        ir_base  = str(row["ir_base"])

        rgb_path = find_tiff_path(rgb_base, rgb_dir)
        ir_path  = find_tiff_path(ir_base,  ir_dir)

        if rgb_path is None or ir_path is None:
            print(f"[Skip] TIFF not found for: {rgb_base}, {ir_base}")
            continue

        rgb_img = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        ir_img  = cv2.imread(ir_path,  cv2.IMREAD_GRAYSCALE)

        if rgb_img is None or ir_img is None:
            print(f"[Skip] Failed to read: '{rgb_path}' or '{ir_path}'")
            continue

        # Resize RGB to IR resolution
        h, w = ir_img.shape
        rgb_resized = cv2.resize(rgb_img, (w, h), interpolation=cv2.INTER_AREA)

        # Split channels (OpenCV loads BGR)
        b, g, r = cv2.split(rgb_resized)

        fused_r = fuse_features(r, ir_img)
        fused_g = fuse_features(g, ir_img)
        fused_b = fuse_features(b, ir_img)

        fused_rgb = cv2.merge([fused_b, fused_g, fused_r])  # BGR order

        out_name = f"{os.path.splitext(rgb_base)[0]}.tiff"
        out_path = os.path.join(output_dir, out_name)

        ok = imwrite_tiff(out_path, fused_rgb)
        if (ok is False) or (not os.path.isfile(out_path)):
            print(f"[ERR] Failed to save: {out_path}")
        else:
            if fused_rgb.shape[:2] != ir_img.shape[:2]:
                print(f"[WARN] Size mismatch: fused {fused_rgb.shape[:2]} vs IR {ir_img.shape[:2]} -> {out_path}")
            else:
                print(f"[OK] Fused @ IR size and saved: {out_path}")

if __name__ == "__main__":
    main()
