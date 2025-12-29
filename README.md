# SAM3 Alpha Matte Extraction

This project implements alpha matte extraction from videos using Meta's Segment Anything Model 3 (SAM3). It includes both a command-line script and a Gradio web interface for easy video processing.

## Overview

The implementation extracts alpha mattes (segmentation masks) from video frames using text prompts. For example, you can segment "goat", "person", "car", or any other object described in natural language.

## Implementation Steps

### Step 1: Install Dependencies

First, install the required Python packages:

```bash
# Install PyTorch (adjust CUDA version as needed)
pip install "torch>=2.2" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install SAM3 from GitHub
pip install git+https://github.com/facebookresearch/sam3.git

# Install additional dependencies
pip install opencv-python pillow gradio einops decord pycocotools psutil
```

**Note**: During implementation, we encountered and fixed several missing dependencies:
- `einops` - Required for SAM3 transformer operations
- `decord` - Required for video loading in training modules
- `pycocotools` - Required for COCO dataset utilities
- `psutil` - Required for multi-GPU video processing

### Step 2: Download SAM3 Checkpoint

The SAM3 model requires a checkpoint file from Hugging Face. You have two options:

#### Option A: Manual Download

1. Visit https://huggingface.co/facebook/sam3
2. Accept the terms and conditions (gated repository)
3. Download `sam3.pt` (approximately 3.45 GB)
4. Save it to `/mnt/sfs/sourang/Sam3/checkpoints/sam3.pt` (or update the path in scripts)

#### Option B: Automatic Download (if authenticated)

If you're authenticated with Hugging Face (`huggingface-cli login`), you can use:

```bash
python download_checkpoint.py
```

Or the scripts will automatically download if `CHECKPOINT_PATH` is set to `None` and you're authenticated.

### Step 3: Project Structure

The project consists of three main files:

1. **`extract_alpha_mattes.py`** - Command-line script for batch processing
2. **`gradio_app.py`** - Web interface for interactive video processing
3. **`download_checkpoint.py`** - Helper script for downloading checkpoints

### Step 4: Command-Line Usage

#### Basic Usage

```bash
cd /mnt/sfs/sourang/Sam3/sam3
python extract_alpha_mattes.py
```

The script processes videos frame-by-frame:
- Loads the SAM3 model
- Processes each frame with the text prompt
- Extracts alpha mattes (union of all detected instances)
- Saves alpha mattes as grayscale PNG files

#### Configuration

Edit the configuration section in `extract_alpha_mattes.py`:

```python
VIDEO_PATH = "/mnt/sfs/sourang/Sam3/sam3/sam3/assets/goat.mp4"
CHECKPOINT_PATH = "/mnt/sfs/sourang/Sam3/checkpoints/sam3.pt"
OUTPUT_DIR = "/mnt/sfs/sourang/Sam3/goat_alpha_mattes"
TEXT_PROMPT = "goat"  # Change to your target object
```

#### Key Implementation Details

**Model Loading**:
- Automatically handles checkpoint validation
- Falls back to Hugging Face download if checkpoint is missing/corrupted
- Provides clear error messages for authentication issues

**Alpha Matte Extraction**:
- Converts SAM3 boolean masks to 8-bit alpha mattes (0-255)
- Takes union across all detected instances
- Handles edge cases (empty masks, different tensor dimensions)

**Video Processing**:
- Frame-by-frame processing using OpenCV
- Progress tracking
- Error handling for corrupted videos

### Step 5: Gradio Web Interface

#### Launch the Interface

```bash
cd /mnt/sfs/sourang/Sam3/sam3
python gradio_app.py
```

The app will start on `http://0.0.0.0:7861` (or next available port).

#### Features

- **Video Upload**: Drag-and-drop or file browser
- **Text Prompt Input**: Describe what to segment (e.g., "goat", "person", "car")
- **Real-time Processing**: Progress bar shows frame-by-frame progress
- **Output Video**: Downloadable alpha matte video
- **Sample Frames Gallery**: Preview of extracted alpha mattes

#### Implementation Challenges Solved

1. **Gradio API Compatibility**:
   - Removed deprecated `type="filepath"` parameter from `gr.Video()`
   - Moved `theme` parameter from `gr.Blocks()` to `demo.launch()`
   - Fixed video file path handling for Gradio 6.2.0

2. **Video Codec Issues**:
   - Implemented multiple codec fallbacks (XVID, MJPG, mp4v, X264)
   - Added ffmpeg fallback when OpenCV codecs unavailable
   - Saves frames as PNG sequence and uses ffmpeg to create video

3. **Gallery Display**:
   - Changed from file paths to PIL Images for direct display
   - Improved frame collection (every 30th frame, first 5, last 5)
   - Added logging for debugging

4. **Port Conflicts**:
   - Set `server_port=None` to auto-select available port
   - Handles port 7860 conflicts gracefully

### Step 6: Troubleshooting

#### Common Issues and Solutions

**Issue**: `ModuleNotFoundError: No module named 'einops'`
- **Solution**: `pip install einops`

**Issue**: `ModuleNotFoundError: No module named 'decord'`
- **Solution**: `pip install decord`

**Issue**: `ModuleNotFoundError: No module named 'pycocotools'`
- **Solution**: `pip install pycocotools`

**Issue**: `ModuleNotFoundError: No module named 'psutil'`
- **Solution**: `pip install psutil`

**Issue**: `GatedRepoError: Cannot access gated repo`
- **Solution**: Visit https://huggingface.co/facebook/sam3 and accept terms, then authenticate with `huggingface-cli login`

**Issue**: `RuntimeError: PytorchStreamReader failed reading zip archive`
- **Solution**: Checkpoint file is corrupted. Re-download from Hugging Face.

**Issue**: `Could not find encoder for codec_id=27`
- **Solution**: The script automatically falls back to ffmpeg. Ensure ffmpeg is installed: `apt-get install ffmpeg`

**Issue**: Gallery images not displaying
- **Solution**: Fixed in latest version - returns PIL Images directly instead of file paths

**Issue**: Port 7860 already in use
- **Solution**: Script auto-selects next available port. Check terminal output for actual port number.

## File Descriptions

### `extract_alpha_mattes.py`

Command-line script for batch video processing.

**Key Functions**:
- `load_sam3_model()`: Loads and validates SAM3 model checkpoint
- `masks_to_alpha()`: Converts SAM3 masks to 8-bit alpha mattes
- `process_video_frames()`: Main processing loop for video frames

**Usage**:
```python
# Edit configuration at top of file
VIDEO_PATH = "path/to/video.mp4"
TEXT_PROMPT = "object_name"
OUTPUT_DIR = "output_directory"

# Run
python extract_alpha_mattes.py
```

### `gradio_app.py`

Web interface built with Gradio for interactive video processing.

**Key Features**:
- Model caching (loads once, reuses for multiple videos)
- Progress tracking with `gr.Progress()`
- Sample frame gallery
- Video output download
- Error handling with user-friendly messages

**Configuration**:
```python
CHECKPOINT_PATH = "/mnt/sfs/sourang/Sam3/checkpoints/sam3.pt"  # Update this
```

### `download_checkpoint.py`

Helper script for downloading SAM3 checkpoint from Hugging Face.

**Usage**:
```bash
python download_checkpoint.py [output_directory]
```

**Requirements**:
- Hugging Face authentication (`huggingface-cli login`)
- Accepted access to gated repository

## Technical Details

### Alpha Matte Format

- **Input**: SAM3 boolean masks (True/False per pixel)
- **Output**: 8-bit grayscale PNG (0 = transparent, 255 = opaque)
- **Processing**: Union of all detected instances per frame

### Video Processing Pipeline

1. Open video with OpenCV (`cv2.VideoCapture`)
2. For each frame:
   - Convert BGR → RGB → PIL Image
   - Run SAM3 inference with text prompt
   - Extract masks from inference state
   - Convert masks to alpha matte
   - Save as PNG (command-line) or write to video (Gradio)
3. Create output video using OpenCV or ffmpeg

### Model Architecture

- **Model**: SAM3 Image Model (848M parameters)
- **Processor**: `Sam3Processor` with 1008px resolution
- **Device**: Auto-detects CUDA/CPU
- **Mode**: Evaluation mode (no gradients)

## Example Output

After processing `goat.mp4` with prompt "goat":
- Individual alpha matte PNGs: `frame_000000.png`, `frame_000001.png`, ...
- Or alpha matte video: `alpha_matte_video.mp4`
- Sample frames displayed in Gradio gallery

## Performance Notes

- **Processing Speed**: ~1-2 seconds per frame (depends on GPU)
- **Memory**: ~4-6 GB GPU memory for model
- **Video Length**: No hard limit, but longer videos take proportionally longer

## Future Enhancements

Potential improvements:
- Batch frame processing for faster throughput
- Support for multiple prompts per video
- Per-instance alpha mattes (separate masks for each object)
- Real-time video preview during processing
- Export options (PNG sequence, video, or both)

## License

This project uses SAM3, which is licensed under the SAM License. See the original SAM3 repository for details: https://github.com/facebookresearch/sam3

## Acknowledgments

- Meta AI Research for SAM3
- Hugging Face for model hosting
- Gradio team for the web interface framework

## Contact

For issues or questions, please open an issue on the GitHub repository.
