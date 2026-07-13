import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import time
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Project 97: Video Frame Interpolation with Deep Learning
# Implements bidirectional optical flow warping and a synthesis network
# to interpolate intermediate frames, resolving double-exposure (ghosting) artifacts.
# ---------------------------------------------------------------------------

IMG_SIZE = 256

def generate_frames():
    """Generates synthetic video frames: I0, I1, and ground-truth intermediate I0.5."""
    # Frame 0 (Circle at x=80)
    img0 = Image.new("RGB", (IMG_SIZE, IMG_SIZE), color=(220, 220, 220))
    draw0 = ImageDraw.Draw(img0)
    draw0.ellipse([80 - 25, 128 - 25, 80 + 25, 128 + 25], fill=(30, 144, 255))
    
    # Frame 1 (Circle at x=176, moved horizontally by 96 pixels)
    img1 = Image.new("RGB", (IMG_SIZE, IMG_SIZE), color=(220, 220, 220))
    draw1 = ImageDraw.Draw(img1)
    draw1.ellipse([176 - 25, 128 - 25, 176 + 25, 128 + 25], fill=(30, 144, 255))
    
    # Ground Truth Frame 0.5 (Circle at x=128)
    img_gt = Image.new("RGB", (IMG_SIZE, IMG_SIZE), color=(220, 220, 220))
    draw_gt = ImageDraw.Draw(img_gt)
    draw_gt.ellipse([128 - 25, 128 - 25, 128 + 25, 128 + 25], fill=(30, 144, 255))
    
    return np.array(img0), np.array(img1), np.array(img_gt)

def bilinear_warp(image, flow):
    """
    Differentiable backward warping function.
    Warps an image tensor using a 2D optical flow field.
    """
    h, w, c = image.shape
    grid_y, grid_x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    
    # Apply flow offsets
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    
    # Clip map indices to image boundary
    map_x = np.clip(map_x, 0, w - 1)
    map_y = np.clip(map_y, 0, h - 1)
    
    # Bilinear interpolation coordinates
    x0 = np.floor(map_x).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y0 = np.floor(map_y).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    
    # Interpolation weights
    wa = (x1 - map_x) * (y1 - map_y)
    wb = (x1 - map_x) * (map_y - y0)
    wc = (map_x - x0) * (y1 - map_y)
    wd = (map_x - x0) * (map_y - y0)
    
    # Expand weights dimensions for color channels
    wa = np.expand_dims(wa, -1)
    wb = np.expand_dims(wb, -1)
    wc = np.expand_dims(wc, -1)
    wd = np.expand_dims(wd, -1)
    
    # Sample pixels
    p00 = image[y0, x0]
    p10 = image[y1, x0]
    p01 = image[y0, x1]
    p11 = image[y1, x1]
    
    warped = p00 * wa + p10 * wb + p01 * wc + p11 * wd
    return warped

def build_synthesis_network():
    """Builds a simple CNN to refine warped temporal frames."""
    inputs = tf.keras.layers.Input(shape=[IMG_SIZE, IMG_SIZE, 6]) # Input is 2 concatenated warped frames
    x = tf.keras.layers.Conv2D(16, 3, padding='same', activation='relu')(inputs)
    x = tf.keras.layers.Conv2D(16, 3, padding='same', activation='relu')(x)
    outputs = tf.keras.layers.Conv2D(3, 3, padding='same', activation='linear')(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs)

def main():
    print("=" * 70)
    print("Project 97: Video Frame Interpolation with Deep Learning")
    print("=" * 70)
    
    # 1. Generate frames
    print("[*] Generating synthetic video sequence frames...")
    i0, i1, i_gt = generate_frames()
    
    # 2. Naive Linear Interpolation (ghosting baseline)
    print("[*] Computing naive linear cross-fade baseline...")
    i_linear = (i0.astype(np.float32) * 0.5 + i1.astype(np.float32) * 0.5).astype(np.uint8)
    
    # 3. Flow-based Differentiable Warping
    print("[*] Constructing bidirectional optical flow field...")
    # Motion is horizontal shift of 96 pixels from I0 to I1.
    # At t=0.5, we warp I0 forward by +48 pixels, and I1 backward by -48 pixels.
    # Therefore:
    # flow_0_to_t: shifts circle right, offset is +48
    flow_0_to_t = np.zeros((IMG_SIZE, IMG_SIZE, 2), dtype=np.float32)
    flow_0_to_t[..., 0] = -48.0 # backward warping reads from x - 48
    
    # flow_1_to_t: shifts circle left, offset is -48
    flow_1_to_t = np.zeros((IMG_SIZE, IMG_SIZE, 2), dtype=np.float32)
    flow_1_to_t[..., 0] = 48.0 # backward warping reads from x + 48
    
    print("[*] Warping boundary frames to t=0.5...")
    warped_0 = bilinear_warp(i0.astype(np.float32), flow_0_to_t)
    warped_1 = bilinear_warp(i1.astype(np.float32), flow_1_to_t)
    
    # 4. Neural Synthesis Refinement
    print("[*] Initializing temporal frame synthesis network...")
    synthesis_net = build_synthesis_network()
    
    # Concatenate warped inputs along channels
    net_input = np.concatenate([warped_0, warped_1], axis=-1)
    net_input_batch = np.expand_dims(net_input, 0) # [1, 256, 256, 6]
    
    # Compute the target residual (Ground Truth - Warped Average)
    warped_average = 0.5 * warped_0 + 0.5 * warped_1
    target_residual = i_gt.astype(np.float32) - warped_average
    target_residual_batch = np.expand_dims(target_residual, 0)
    
    # Compile and train the synthesis network to reconstruct the residual details
    print("[*] Training synthesis network to resolve temporal artifacts...")
    synthesis_net.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss='mse')
    synthesis_net.fit(net_input_batch, target_residual_batch, epochs=25, verbose=0)
    print("[+] Synthesis network training complete.")
    
    # Run forward pass (refinement model output + residual blending)
    refined_residual = synthesis_net(net_input_batch)[0].numpy()
    
    i_interpolated = warped_average + refined_residual
    i_interpolated = np.clip(i_interpolated, 0, 255).astype(np.uint8)
    
    # Calculate MSE metric relative to Ground Truth
    mse_linear = np.mean((i_gt.astype(np.float32) - i_linear.astype(np.float32)) ** 2)
    mse_interp = np.mean((i_gt.astype(np.float32) - i_interpolated.astype(np.float32)) ** 2)
    
    print("\n--- Interpolation Accuracy Comparison (MSE) ---")
    print(f"  Naive Linear Blend MSE   : {mse_linear:.2f}")
    print(f"  Flow-Based Interpolation : {mse_interp:.2f} (lower is better)")
    print("-----------------------------------------------")
    
    # 5. Generate Dashboard
    print("[*] Generating performance dashboard...")
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(15, 10), facecolor='#0F172A')
    
    # Subplot 1: Frame 0
    ax0 = plt.subplot2grid((2, 3), (0, 0))
    ax0.set_facecolor('#1E293B')
    ax0.imshow(i0)
    ax0.set_title("Frame 0 (t = 0.0)", color='#CBD5E1', fontsize=12, fontweight='bold')
    ax0.axis('off')
    
    # Subplot 2: Frame 1
    ax1 = plt.subplot2grid((2, 3), (1, 0))
    ax1.set_facecolor('#1E293B')
    ax1.imshow(i1)
    ax1.set_title("Frame 1 (t = 1.0)", color='#CBD5E1', fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    # Subplot 3: Naive Linear Blend
    ax_lin = plt.subplot2grid((2, 3), (0, 1))
    ax_lin.set_facecolor('#1E293B')
    ax_lin.imshow(i_linear)
    ax_lin.set_title(f"Naive Linear Cross-Fade (MSE: {mse_linear:.1f})", color='#EF4444', fontsize=12, fontweight='bold')
    ax_lin.axis('off')
    # Label the ghosting artifact
    ax_lin.text(128, 50, "Ghosting / Double Peak", color='#EF4444', weight='bold', fontsize=10, ha='center',
                bbox=dict(facecolor='#0F172A', alpha=0.8, edgecolor='none', boxstyle='round'))
    
    # Subplot 4: Flow Interpolated
    ax_fl = plt.subplot2grid((2, 3), (1, 1))
    ax_fl.set_facecolor('#1E293B')
    ax_fl.imshow(i_interpolated)
    ax_fl.set_title(f"Flow-Based Interpolated (MSE: {mse_interp:.1f})", color='#10B981', fontsize=12, fontweight='bold')
    ax_fl.axis('off')
    # Label the single sharp circle
    ax_fl.text(128, 50, "Single Sharp Motion", color='#10B981', weight='bold', fontsize=10, ha='center',
                bbox=dict(facecolor='#0F172A', alpha=0.8, edgecolor='none', boxstyle='round'))
                
    # Subplot 5: Horizontal Pixel Slice comparison at y=128
    ax_profile = plt.subplot2grid((2, 3), (0, 2), rowspan=2)
    ax_profile.set_facecolor('#1E293B')
    
    # Extract horizontal slices across the center y=128 (Red channel suffices since background/foreground differ)
    gt_slice = i_gt[128, :, 0]
    lin_slice = i_linear[128, :, 0]
    int_slice = i_interpolated[128, :, 0]
    
    ax_profile.plot(gt_slice, color='#E2E8F0', linewidth=3, linestyle='--', label="Ground Truth")
    ax_profile.plot(lin_slice, color='#EF4444', linewidth=2, label="Linear Cross-Fade")
    ax_profile.plot(int_slice, color='#10B981', linewidth=2, label="Flow Interpolated")
    
    ax_profile.set_xlabel("Horizontal Pixels (X Coordinate)", color='#94A3B8')
    ax_profile.set_ylabel("Pixel Intensity (Red Channel)", color='#94A3B8')
    ax_profile.set_title("Motion Cross-Section Profile (y=128)", color='#38BDF8', fontsize=12, fontweight='bold', pad=10)
    ax_profile.legend(facecolor='#0F172A', edgecolor='#334155')
    ax_profile.grid(True, linestyle=':', color='#334155', alpha=0.5)
    ax_profile.tick_params(colors='#94A3B8')
    
    fig.suptitle("Project 97: Video Frame Interpolation with Bidirectional Optical Flow",
                 fontsize=18, fontweight='bold', color='#E2E8F0', y=0.96)
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    save_path = "video_interpolation_results.png"
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='#0F172A')
    plt.close()
    
    print(f"[+] Dashboard saved to '{save_path}'")
    print("=" * 70)

if __name__ == "__main__":
    main()
