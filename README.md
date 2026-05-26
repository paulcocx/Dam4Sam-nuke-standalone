# DAM4SAM (Nuke Standalone Segmenter & Tracker)

DAM4SAM is a high-performance standalone PySide6-based segmenter and tracker designed specifically for Nuke VFX pipelines. It leverages **Segment Anything (SAM-1 ViT-H)** for extremely precise initial keyframe segmentation and **SAM-2.1 (Hiera)** for high-fidelity temporal tracking and bidirectional mask propagation.

Developed to bridge the gap between AI-driven computer vision models and professional rotoscoping, DAM4SAM features interactive zoom and pan navigation, an integrated manual brush refinement engine, lag-free timeline playback, multi-object separate sequence outputs, and isolated socket-based dynamic port communication for multiple Nuke instances.

---

## Key Features

### 🔍 Interactive Viewport (Nuke-Style Navigation)
* **Smooth Zooming:** Scroll wheel zooms smoothly centered at your mouse cursor.
* **Effortless Panning:** Middle mouse click and drag (or `Alt` + Left click and drag) pans around the zoomed view.
* **Fit View:** Press the **`F`** key to instantaneously fit the image back into the viewport bounds.
* **Coordinate Accuracy:** Inverted transformation matrices guarantee that manual brush strokes and point placements remain $100\%$ accurate regardless of current zoom and pan offsets.

### 🖌️ Interactive Brush Tool & AI Blending (Butter-Smooth)
* **Dual Interaction Mode:** Toggle instantly between **📍 Point Mode** (standard positive/negative clicks) and **🖌️ Brush Mode**.
* **Flexible Stroke Actions:** Brush in **Paint FG** (green outline) to add to your mask, or **Erase BG** (red outline) to subtract.
* **Adjustable Size:** Control your brush radius from `2px` to `100px` with a slider, with a dynamically scaled circle outline previewed under your cursor.
* **Performance Blending:** Features hyper-optimized **16-bit integer blending directly in `uint8` with bit shifts (`>> 8`)**, speeding up display overlays by up to **50x** (< 1ms CPU time).
* **FPS Throttler:** During active dragging, redraw updates are throttled to a maximum of **30 FPS**, eliminating lags while guaranteeing fully sharp, high-res mask generation upon mouse release.

### 🎞️ Playback Controls & Frame Caching
* **Interactive Timeline:** Scrub through sequences or extracted video frames using a dynamic slider.
* **Standard Controls:** Standard buttons for `⏮ Previous Frame`, `▶ Play / ⏸ Pause` looping playback (~10 FPS), and `⏭ Next Frame`.
* **SAM Playback Bypassing:** Computational model predictions are completely bypassed during playback. The player pulls pre-processed frames directly from a RAM cache (up to `150` frames limit), enabling full-speed lag-free playback.
* **Adaptive Stop:** The moment you click **Pause**, the active frame is automatically initialized in the SAM predictor so you can start segmenting right away.

### 🔄 Bidirectional Temporal Tracking (Late-Appearing Objects)
* Ideal for objects that enter the scene in the middle of a clip.
* Navigate to **any frame** on the timeline, draw or click your mask, and click **🚀 Start Tracking & Save**.
* The tracker will automatically perform a unified double-run:
  1. Track **backwards** from the keyframe down to frame `0`.
  2. Re-initialize and track **forwards** from the keyframe up to the final frame.
  3. Merge and save the results chronologically.

### 🎭 Combined vs Separate Multi-Object Tracking
* When tracking multiple stored masks, you are prompted to choose:
  * **Track Combined (Sloučit a spočítat dohromady):** Merges all masks and outputs a single tracked sequence (one folder).
  * **Track Separately (Spočítat každou zvlášť):** Sequentially tracks each mask individually, saving them in separate folders (e.g. `tracked_mask1_alpha`, `tracked_mask2_alpha`).
* **Nuke Batch Loader:** Clicking **📥 Load Result to Nuke** automatically detects all separate output directories and spawns **a separate Read node for each mask** in Nuke with a single click!

### 🎨 Color-Coded Mask Stack
* Each mask added to the stack generates a beautiful, rounded **color swatch icon** next to its name.
* Foreground text colors of list items are dynamically matched to their respective mask colors overlaid on the viewport for absolute clarity.

---

## Credits & License

* **GUI Development & Pipeline Integration:** **Pavel Kohout**
* **GUI License:** **Apache License 2.0** (governing Pavel Kohout's GUI and integration codebase additions).
* **Core Segment Anything (SAM-1) Model:** Developed by Meta AI. Licensed under the [Apache License 2.0](https://github.com/facebookresearch/segment-anything/blob/main/LICENSE).
* **Segment Anything 2 (SAM-2) Tracker:** Developed by Meta AI. Licensed under the [BSD 3-Clause License](https://github.com/facebookresearch/segment-anything-2/blob/main/LICENSE).

---

## Checkpoint Downloads

To run the application, you must download the respective pre-trained model weights.

### 1. SAM-1 Keyframe Segmenter (Required)
Download the `ViT-H` Huge model checkpoint and place it directly in the **project root directory**:
* **[sam_vit_h_4b8939.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)** (2.5 GB)

### 2. SAM-2.1 Temporal Trackers (Required)
Download the SAM 2.1 Hiera weights and place them inside the **`checkpoints/`** folder:
* **[sam2.1_hiera_large.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt)** (Recommended - 898 MB)
* **[sam2.1_hiera_base_plus.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt)** (353 MB)
* **[sam2.1_hiera_small.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt)** (185 MB)
* **[sam2.1_hiera_tiny.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt)** (76 MB)

---

## Installation & Setup

### ⚡ Unified GPU Compatibility (RTX 30, 40, & 50)
Thanks to modern **PyTorch 2.12+ and CUDA 13.2+ / 12.8+** runtime support, GPU environment configuration is fully unified! 
Whether your workstation is running an **RTX 30-series (Ampere)**, **RTX 40-series (Ada Lovelace)**, or the latest **RTX 50-series (Blackwell)** GPU, a single environment config is now used. PyTorch compiles and routes commands to the appropriate Compute Capability (8.6, 8.9, or 10.0) natively out of the box.

Use the unified `environment.yaml` configuration to set up your environment.

### Windows Workstation (Miniconda / Anaconda Prompt)

1. Open **Anaconda Prompt** from the Start Menu.
2. Navigate to your local project directory:
   ```cmd
   cd C:\path\to\your\.nuke\DAM4SAM
   ```
3. Create the local Conda environment (optimized to bypass complex C++ compilation on Windows):
   ```cmd
   conda env create -f environment.yaml -p .\env
   ```
4. Activate the newly created environment:
   ```cmd
   conda activate .\env
   ```
5. Install the core Segment Anything package:
   ```cmd
   pip install git+https://github.com/facebookresearch/segment-anything.git
   ```

### Linux Workstation

1. Open your terminal.
2. Navigate to your project directory:
   ```bash
   cd ~/.nuke/DAM4SAM
   ```
3. Create the local Conda environment:
   ```bash
   conda env create -f environment.yaml -p ./env_lin
   ```
4. Activate the environment:
   ```bash
   conda activate ./env_lin
   ```
5. Install the core Segment Anything package:
   ```bash
   pip install git+https://github.com/facebookresearch/segment-anything.git
   ```

*(Note: Legacy/specific configs `env_rtx40.yaml` and `env_rtx50.yaml` remain available in the repository if you need to target explicit CUDA 12.1 or CUDA 12.8 builds respectively).*

---

## Nuke Pipeline Integration

To configure automatic launching, dynamic Nuke port server reception, and direct sequence loading back into Nuke, set up the following scripts in your `.nuke` folder:

### 1. Launcher and Server Scripts
Save `damsam_launcher.py` and `dc_launchers.py` inside your `~/.nuke/python_scripts/` directory.

### 2. Configure `~/.nuke/menu.py`
Add the following code block to your Nuke `menu.py` file to load scripts, initialize the background receiver server on startup, and build the top-level Nuke menu items:

```python
# ==============================================================================
# AI TOOLS - DAM4SAM INTEGRATION
# ==============================================================================
import nuke
import os
import sys

# 1. Add python scripts path to sys.path
nuke_scripts_path = os.path.join(os.path.expanduser('~'), '.nuke', 'python_scripts')
if nuke_scripts_path not in sys.path:
    sys.path.append(nuke_scripts_path)

# 2. Spawns background communication socket server (required for receiving tracked mask commands)
try:
    from dc_launchers import start_nuke_server
    start_nuke_server()
except Exception as e:
    print(f"AITools ERROR: Failed to launch communication server: {e}")

# 3. Create AITools menu bar inside Nuke GUI
try:
    ai_tools_menu = nuke.menu("Nuke").addMenu("AITools")
    ai_tools_menu.addCommand("Launch DAM4SAM", "import damsam_launcher; damsam_launcher.launch()")
except Exception as e:
    print(f"AITools ERROR: Failed to create Nuke menu: {e}")
```
