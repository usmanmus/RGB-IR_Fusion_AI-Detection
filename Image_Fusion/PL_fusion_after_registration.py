import cv2  # OpenCV for image processing
import numpy as np  # NumPy for matrix and numerical operations
import os  # OS module for file paths
import csv  # CSV reader for loading image pairs

# === Directory paths ===
base_dir = r"C:\Users\HP\Desktop\Musa\raft2"  # Base directory with registered images
rgb_dir = os.path.join(base_dir, "rgb")  # Folder with registered RGB images
ir_dir = os.path.join(base_dir, "ir")  # Folder with normalized IR images
fused_dir = os.path.join(base_dir, "hsv2_fused")  # Output folder for fused RGB-IR results
pair_csv = r"C:\Users\HP\Desktop\Musa\fixed_image_pairs.csv"  # CSV with image pair base names

# Create the fused output folder if it doesn’t exist
os.makedirs(fused_dir, exist_ok=True)

# === Read fixed pairs from CSV ===
with open(pair_csv, 'r') as f:
    reader = csv.DictReader(f)  # Parse CSV into dictionary format
    pairs = [(str(row['ir_base']), str(row['rgb_base'])) for row in reader]  # Extract IR and RGB base names

# === Loop through each fixed pair ===
for ir_base, rgb_base in pairs:
    print(f"Fusing: {rgb_base} with {ir_base}")  # Status log

    # Corrected: Use .tiff extension for input images
    rgb_path = os.path.join(rgb_dir, f"{rgb_base}.tiff")  # Path to RGB image
    ir_path = os.path.join(ir_dir, f"{ir_base}.tiff")  # Path to IR image

    if not os.path.exists(rgb_path) or not os.path.exists(ir_path):
        print(f"Missing file for: {rgb_base}.tiff or {ir_base}.tiff")  # Handle missing files, adjusted print
        continue

    vis_bgr = cv2.imread(rgb_path)  # Load RGB image (in BGR format)
    ir_gray = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)  # Load IR image as grayscale

    # Check if images were loaded successfully
    if vis_bgr is None:
        print(f"Error: Could not load RGB image from {rgb_path}")
        continue
    if ir_gray is None:
        print(f"Error: Could not load IR image from {ir_path}")
        continue
    # Ensure images have the same dimensions before proceeding
    if vis_bgr.shape[:2] != ir_gray.shape[:2]:
        print(f"Warning: Image dimensions mismatch for {rgb_base} and {ir_base}. Skipping pair.")
        continue

    # === HSV Conversion & Channel Split ===
    vis_hsv = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2HSV)  # Convert RGB image to HSV color space
    h_channel, s_channel, v_channel = cv2.split(vis_hsv)  # Split HSV into channels

    V = v_channel.astype(np.float32)  # Convert value channel to float32 for processing
    IR = ir_gray.astype(np.float32)  # Convert IR to float32 for processing

    # === Local contrast and gradient computation ===
    win_size = 7  # Size of morphological kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (win_size, win_size))  # Rectangular kernel

    # Local contrast for RGB
    max_vis = cv2.dilate(V, kernel)  # Local max filter
    min_vis = cv2.erode(V, kernel)  # Local min filter
    local_contrast_vis = max_vis - min_vis  # Contrast = max - min

    # Local contrast for IR
    max_ir = cv2.dilate(IR, kernel)
    min_ir = cv2.erode(IR, kernel)
    local_contrast_ir = max_ir - min_ir

    # Gradient magnitude for RGB
    grad_x_vis = cv2.Sobel(V, cv2.CV_32F, 1, 0, ksize=3)  # Horizontal gradient
    grad_y_vis = cv2.Sobel(V, cv2.CV_32F, 0, 1, ksize=3)  # Vertical gradient
    grad_mag_vis = cv2.magnitude(grad_x_vis, grad_y_vis)  # Gradient magnitude
    max_grad_vis = cv2.dilate(grad_mag_vis, kernel)  # Dilate for better visibility

    # Gradient magnitude for IR
    grad_x_ir = cv2.Sobel(IR, cv2.CV_32F, 1, 0, ksize=3)
    grad_y_ir = cv2.Sobel(IR, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag_ir = cv2.magnitude(grad_x_ir, grad_y_ir)
    max_grad_ir = cv2.dilate(grad_mag_ir, kernel)

    # === Fusion Weights ===
    mu = 0.5  # Blend factor for contrast vs gradient
    W_vis = mu * local_contrast_vis + (1 - mu) * max_grad_vis  # Combined weight for RGB
    W_ir = mu * local_contrast_ir + (1 - mu) * max_grad_ir  # Combined weight for IR

    g = 0.5  # Gamma adjustment factor
    W_vis_adjusted = np.power(W_vis, g)  # Non-linear contrast boost for RGB weight
    W_vis_adjusted = cv2.dilate(W_vis_adjusted, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))  # Slight dilation

    # Normalize weights so they sum to 1
    W_sum = W_vis_adjusted + W_ir + 1e-6  # Prevent divide-by-zero
    W_vis_norm = W_vis_adjusted / W_sum
    W_ir_norm = W_ir / W_sum

    # === Laplacian Pyramid Builder ===
    def build_laplacian_pyramid(img, levels):
        gaussian_pyr = [img.astype(np.float32)]  # Start with original image
        for _ in range(levels):  # Create Gaussian pyramid
            # Ensure the image is large enough to be downsampled
            if gaussian_pyr[-1].shape[0] < 2 or gaussian_pyr[-1].shape[1] < 2:
                break # Cannot downsample further
            gaussian_pyr.append(cv2.pyrDown(gaussian_pyr[-1]))
        laplacian_pyr = []
        for i in range(len(gaussian_pyr) - 1):  # Compute Laplacian = current - upsampled(next)
            size = (gaussian_pyr[i].shape[1], gaussian_pyr[i].shape[0])
            upsampled = cv2.pyrUp(gaussian_pyr[i + 1], dstsize=size)
            # Ensure dimensions match exactly for subtraction, handle potential off-by-one from pyrUp
            if upsampled.shape != gaussian_pyr[i].shape:
                upsampled = cv2.resize(upsampled, (gaussian_pyr[i].shape[1], gaussian_pyr[i].shape[0]))
            lap = cv2.subtract(gaussian_pyr[i], upsampled)
            laplacian_pyr.append(lap)
        laplacian_pyr.append(gaussian_pyr[-1])  # Append smallest level (residual)
        return laplacian_pyr

    levels = 4  # Number of pyramid levels
    lap_pyr_vis = build_laplacian_pyramid(V, levels)  # RGB Laplacian pyramid
    lap_pyr_ir = build_laplacian_pyramid(IR, levels)  # IR Laplacian pyramid

    # Ensure pyramid levels are consistent
    if len(lap_pyr_vis) != len(lap_pyr_ir):
        print(f"Warning: Laplacian pyramid levels mismatch for {rgb_base} and {ir_base}. Skipping pair.")
        continue
    
    weight_pyr = [W_ir_norm.astype(np.float32)]  # Start with IR weight map
    for _ in range(levels):  # Create Gaussian pyramid of IR weight map
        if weight_pyr[-1].shape[0] < 2 or weight_pyr[-1].shape[1] < 2:
            break # Cannot downsample further
        weight_pyr.append(cv2.pyrDown(weight_pyr[-1]))

    # Ensure weight pyramid has enough levels for fusion
    if len(weight_pyr) < len(lap_pyr_vis):
        print(f"Warning: Weight pyramid levels insufficient for {rgb_base} and {ir_base}. Skipping pair.")
        continue

    # === Fuse pyramid layers ===
    fused_pyr = []
    for k in range(len(lap_pyr_vis) - 1): # Exclude the base (coarsest) level for this loop
        W = cv2.resize(weight_pyr[k], (lap_pyr_vis[k].shape[1], lap_pyr_vis[k].shape[0]))  # Match size
        fused = W * lap_pyr_ir[k] + (1 - W) * lap_pyr_vis[k]  # Blend IR and RGB layers
        fused_pyr.append(fused)

    # === Fuse the lowest (coarsest) level ===
    # This is the last level of the Laplacian pyramid, which is effectively the downsampled Gaussian image
    W_low = cv2.resize(weight_pyr[len(lap_pyr_vis) - 1], (lap_pyr_vis[len(lap_pyr_vis) - 1].shape[1], lap_pyr_vis[len(lap_pyr_vis) - 1].shape[0]))
    fused_low = W_low * lap_pyr_ir[len(lap_pyr_vis) - 1] + (1 - W_low) * lap_pyr_vis[len(lap_pyr_vis) - 1]


    # === Reconstruct final fused Value channel ===
    fused_V = fused_low.copy()
    # Iterate from the second to last level (fused_pyr has one less level than lap_pyr_vis)
    # Reconstruct in reverse order, from smallest to largest
    for k in range(len(fused_pyr) - 1, -1, -1):
        size = (fused_pyr[k].shape[1], fused_pyr[k].shape[0])
        fused_V = cv2.pyrUp(fused_V, dstsize=size) 
        # Ensure dimensions match exactly for addition after upsampling
        if fused_V.shape != fused_pyr[k].shape:
            fused_V = cv2.resize(fused_V, (fused_pyr[k].shape[1], fused_pyr[k].shape[0]))
        fused_V += fused_pyr[k]
        
    fused_V = np.clip(fused_V, 0, 255).astype(np.uint8)  # Clip to valid range

    # === Merge into final fused BGR image ===
    fused_hsv = cv2.merge([h_channel, s_channel, fused_V])  # Replace V channel
    fused_bgr = cv2.cvtColor(fused_hsv, cv2.COLOR_HSV2BGR)  # Convert back to BGR

    # === Save result ===
    # Corrected: Save output as .tiff
    fused_path = os.path.join(fused_dir, f"{rgb_base}.tiff") 
    cv2.imwrite(fused_path, fused_bgr)
    print(f"Saved fused image: {fused_path}")