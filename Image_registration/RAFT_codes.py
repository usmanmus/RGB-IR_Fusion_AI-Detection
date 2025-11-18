import os
import cv2
import torch
import pandas as pd
import numpy as np
import sys

# === Set CUDA ===
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

# === Add RAFT repo path ===
sys.path.append("/workspace/RAFT") # Clone the repo from github: https://github.com/princeton-vl/RAFT and load in the server

# === Load RAFT ===
from core.raft import RAFT
from core.utils.utils import InputPadder
class DotDict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __contains__ = dict.__contains__

args = DotDict({
    'small': False,
    'mixed_precision': False,
    'dropout': 0,
    'alternate_corr': False
})
raft = RAFT(args).to(DEVICE).eval()
# === Load RAFT checkpoint safely by removing "module." prefix ===
raft_ckpt_path = "/workspace/RAFT/models/raft-things.pth"
raft_ckpt = torch.load(raft_ckpt_path, map_location=DEVICE)

# Remove "module." prefix from keys
new_raft_state_dict = {}
for k, v in raft_ckpt.items():
    new_k = k.replace("module.", "") if k.startswith("module.") else k
    new_raft_state_dict[new_k] = v

raft.load_state_dict(new_raft_state_dict)
print("RAFT weights loaded after stripping 'module.' prefix")

# === Utility function ===
def normalize_tensor(img_np):
    # Ensure tensor is 3-channel if it's RGB for RAFT input, or 1-channel for IR
    if len(img_np.shape) == 2: # Grayscale image
        norm = 255.0 if img_np.dtype == np.uint8 else 65535.0
        return torch.from_numpy(img_np.astype(np.float32) / norm).unsqueeze(0).unsqueeze(0).to(DEVICE)
    elif len(img_np.shape) == 3: # Color image (H, W, C)
        norm = 255.0 if img_np.dtype == np.uint8 else 65535.0
        # Convert HWC to NCHW
        return torch.from_numpy(img_np.astype(np.float32) / norm).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    else:
        raise ValueError("Unsupported image shape for normalize_tensor")


# === I/O Paths ===
rgb_dir = "/workspace/RGB"
ir_dir = "/workspace/IR"
pair_csv = "/workspace/fixed_image_pairs.csv"
output_rgb = "/workspace/raft2/rgb"
output_ir = "/workspace/raft2/ir"
os.makedirs(output_rgb, exist_ok=True)
os.makedirs(output_ir, exist_ok=True)

# === Load image pairs ===
pairs = pd.read_csv(pair_csv)
print(f"Found {len(pairs)} image pairs to process")

for i, row in pairs.iterrows():
    rgb_base = row["rgb_base"]
    ir_base = row["ir_base"]
    rgb_path = os.path.join(rgb_dir, f"{rgb_base}.tiff")
    ir_path = os.path.join(ir_dir, f"{ir_base}.tiff")

    print(f"\n[{i}] Processing pair: RGB={rgb_base} | IR={ir_base}")

    # === Verify files exist ===
    if not os.path.exists(rgb_path):
        print(f"Missing RGB: {rgb_path}")
        continue
    if not os.path.exists(ir_path):
        print(f"Missing IR: {ir_path}")
        continue

    # === Load images ===
    # Load RGB image in colour (3 channels)
    rgb_img = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    ir_img = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)

    # === Validate image loading ===
    if rgb_img is None:
        print(f"Failed to load RGB: {rgb_path}")
        continue
    if ir_img is None:
        print(f"Failed to load IR: {ir_path}")
        continue
    
    # Ensure RGB image is 3-channel
    if len(rgb_img.shape) == 2:
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_GRAY2BGR)

    # === Check for blank images ===
    if np.all(ir_img == 0) or np.mean(ir_img) < 1:
        print(f"IR image is blank: min={ir_img.min()}, max={ir_img.max()}, mean={ir_img.mean():.1f}")
        continue
    if np.all(rgb_img == 0) or np.mean(rgb_img) < 1:
        print(f"RGB image is blank: min={rgb_img.min()}, max={rgb_img.max()}, mean={rgb_img.mean():.1f}")
        continue

    print(f"Images loaded: IR={ir_img.shape}, RGB={rgb_img.shape}")
    print(f"Image stats - IR: min={ir_img.min()}, max={ir_img.max()}, mean={ir_img.mean():.1f}")
    print(f"Image stats - RGB: min={rgb_img.min()}, max={rgb_img.max()}, mean={rgb_img.mean():.1f}")

    # === Resize RGB to match IR dimensions ===
    # This step is retained as RAFT expects input images of the same dimensions.
    # cv2.resize handles 3-channel images correctly.
    rgb_resized = cv2.resize(rgb_img, (ir_img.shape[1], ir_img.shape[0]))
    print(f"Resized RGB to: {rgb_resized.shape}")

    # === Local refinement with RAFT ===
    try:
        # RAFT will now operate directly on the resized RGB and IR images.
        # img1 (IR) is grayscale, so normalize_tensor will make it (1,1,H,W) then repeat makes (1,3,H,W)
        # img2 (RGB) is color, so normalize_tensor will make it (1,3,H,W)
        img1 = normalize_tensor(ir_img).repeat(1, 3, 1, 1) # IR is grayscale, so repeat to 3 channels for RAFT
        img2 = normalize_tensor(rgb_resized) # RGB is already 3 channels from imread and resize
        
        padder = InputPadder(img1.shape)
        img1, img2 = padder.pad(img1, img2)

        with torch.no_grad():
            _, flow_up = raft(img1, img2, iters=20, test_mode=True)

        flow = flow_up[0].permute(1, 2, 0).cpu().numpy()
        h, w, c = rgb_resized.shape # Get dimensions from the 3-channel resized RGB image
        grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float32)
        remap = grid + flow
        # Apply remap to the 3-channel rgb_resized image
        registered_rgb_final = cv2.remap(rgb_resized, remap[..., 0], remap[..., 1], 
                                         interpolation=cv2.INTER_LINEAR, 
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        print("Applied local refinement with RAFT")
    except Exception as e:
        print(f"RAFT processing failed: {str(e)}")
        registered_rgb_final = rgb_resized # Fallback to just resized image
        print("RAFT failed, saving resized RGB without further registration.")

    # === Save outputs ===
    # registered_rgb_final will now be 3-channel, so saving will preserve that.
    cv2.imwrite(os.path.join(output_rgb, f"{rgb_base}.tiff"), registered_rgb_final.astype(np.uint8))
    cv2.imwrite(os.path.join(output_ir, f"{ir_base}.tiff"), ir_img) # IR remains grayscale
    print(f"Saved registered images for pair {i}")

    print(f"[{i}] Successfully processed: {rgb_base} ↔ {ir_base}")

print("\n Processing completed")