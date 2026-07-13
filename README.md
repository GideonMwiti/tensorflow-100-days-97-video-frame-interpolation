# Project 97: Video Frame Interpolation with Deep Learning

This repository implements a **Bidirectional Optical Flow and Neural Synthesis** pipeline for video frame interpolation. Given two boundaries $I_0$ (at $t=0.0$) and $I_1$ (at $t=1.0$), the system calculates motion vectors, warps both frames to an intermediate time step $t=0.5$ using a differentiable bilinear sampler, and uses a Convolutional Neural Network (CNN) to synthesize and refine the final intermediate frame.

---

## Technical and Mathematical Overview

### 1. Naive Linear Blending (Cross-Fading)
A naive temporal interpolation computes a weighted pixel-wise average of the boundaries:

$$I_{\text{blend}}(x, y) = (1 - t) \cdot I_0(x, y) + t \cdot I_1(x, y)$$

For fast-moving objects, this causes a **ghosting (double-exposure) artifact**, visible as a split/faded shape because the spatial displacement of pixels is not modeled.

### 2. Optical Flow-Based Warping (Super SloMo)
To create smooth transitions, we estimate bidirectional optical flow fields:
- **$F_{0 \to 1}$:** Forward flow vector mapping pixels from $I_0$ to $I_1$.
- **$F_{1 \to 0}$:** Backward flow vector mapping pixels from $I_1$ to $I_0$.

At intermediate time $t=0.5$, we approximate the flows to warp the boundaries:

$$F_{t \to 0} = -t \cdot F_{0 \to 1}, \quad F_{t \to 1} = (1 - t) \cdot F_{0 \to 1}$$

Both frames are backward-warped using a **differentiable bilinear sampler**:

$$W_0(I_0, F_{t \to 0})(x, y) = I_0(x + F_{t \to 0}^x(x,y), \, y + F_{t \to 0}^y(x,y))$$

$$W_1(I_1, F_{t \to 1})(x, y) = I_1(x + F_{t \to 1}^x(x,y), \, y + F_{t \to 1}^y(x,y))$$

### 3. Synthesis Refinement Network
We concatenate the warped frames $W_0$ and $W_1$ along the channels dimension and feed them into a CNN synthesis network $g_\theta$ to output a residual refinement map:

$$I_t = \left( (1-t) W_0 + t W_1 \right) + g_\theta\left( [W_0 \,;\, W_1] \right)$$

This network fills in occlusion zones, removes boundary warping artifacts, and sharpens details.

---

## Pipeline Flow

```
[Frame I0 (t=0)] ──► [Bilinear Sampler] ◄── [Flow F_t_to_0] ──┐
                               │                              │
                               ▼ Warped W0                    │
                        ┌──────────────┐                      ▼
                        │  Average &   │ ◄─── Concatenated ┌───────────────────┐
                        │  Synthesis   │                   │ Synthesis Network │
                        │  Refinement  │ ◄──────────────── │        CNN        │
                        └──────┬───────┘                   └───────────────────┘
                               │
                               ▼ Warped W1
[Frame I1 (t=1)] ──► [Bilinear Sampler] ◄── [Flow F_t_to_1] ──┘
                               │
                               ▼
                        [Output Frame It]
```

---

## Getting Started

### Prerequisites
Install TensorFlow, PIL, and matplotlib:

```bash
pip install tensorflow numpy pillow matplotlib
```

### Running the Script
Run the interpolation pipeline:

```bash
python main.py
```

---

## Results & Visual Dashboard

Upon execution, the script generates a performance dashboard saved as `video_interpolation_results.png`.

The dashboard displays:
1. **Frame 0 & Frame 1:** The visual boundary frames illustrating a fast horizontal shift.
2. **Naive Linear Cross-Fade:** Highlights the ghosting double-exposure artifact (MSE comparison).
3. **Flow-Based Interpolated Output:** Displays the clean, sharp single circle reconstructed in the middle.
4. **Motion Cross-Section Profile:** Plots pixel intensity slices along the movement line, showing how flow-based sampling aligns with the ground-truth peak, whereas cross-fading shows two distinct peaks.
