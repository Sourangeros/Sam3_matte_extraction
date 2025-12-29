import os
import cv2
import torch
import numpy as np
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# --------- Configuration ---------

VIDEO_PATH = "/mnt/sfs/sourang/Sam3/sam3/sam3/assets/goat.mp4"
CHECKPOINT_PATH = None  # Set to None to auto-download from Hugging Face, or provide path to local checkpoint
OUTPUT_DIR = "/mnt/sfs/sourang/Sam3/goat_alpha_mattes"         # where alpha mattes will be saved
TEXT_PROMPT = "goat"                                           # change to your target concept

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------- Model / Processor Setup ---------

def load_sam3_model(checkpoint_path: str = None, device: str = "cuda"):
    """
    Build the SAM3 image model and processor using a local checkpoint or downloading
    from the Hugging Face repo `facebook/sam3`.
    """
    # If checkpoint path is provided, check if it exists
    if checkpoint_path is not None:
        if not os.path.exists(checkpoint_path):
            print(f"Warning: Checkpoint not found at: {checkpoint_path}")
            print("Falling back to automatic download from Hugging Face...")
            checkpoint_path = None
        else:
            # Try to verify checkpoint is valid by attempting to load it
            try:
                import torch
                # Quick check: try to open the file
                with open(checkpoint_path, 'rb') as f:
                    # Just check if we can read the header
                    f.read(1024)
            except Exception as e:
                print(f"Warning: Checkpoint file appears corrupted: {e}")
                print("Falling back to automatic download from Hugging Face...")
                checkpoint_path = None
    
    # Use automatic download from Hugging Face if no valid checkpoint path
    try:
        model = build_sam3_image_model(
            checkpoint_path=checkpoint_path,
            device=device,
            eval_mode=True,
            load_from_HF=(checkpoint_path is None),  # Auto-download if no checkpoint provided
        )
    except Exception as e:
        if "GatedRepoError" in str(type(e).__name__) or "403" in str(e):
            raise RuntimeError(
                "Cannot access SAM3 checkpoint. The Hugging Face repo is gated.\n"
                "Please:\n"
                "1. Request access at https://huggingface.co/facebook/sam3\n"
                "2. Authenticate: run 'huggingface-cli login' or 'hf auth login'\n"
                "3. Or provide a valid local checkpoint path in CHECKPOINT_PATH"
            ) from e
        elif "central directory" in str(e) or "zip archive" in str(e):
            raise RuntimeError(
                f"Checkpoint file appears corrupted: {checkpoint_path}\n"
                "Please re-download the checkpoint from https://huggingface.co/facebook/sam3\n"
                "Or authenticate with Hugging Face to auto-download."
            ) from e
        else:
            raise
    
    processor = Sam3Processor(model, device=device)
    return model, processor


# --------- Alpha Matte Extraction Logic ---------

def masks_to_alpha(masks: torch.Tensor) -> np.ndarray:
    """
    Convert SAM3 masks to a single alpha matte.
    `masks` is expected to be (N, H, W) boolean tensor from SAM3 processor.

    - We take the union across instances.
    - Output is uint8 array in [0, 255], suitable as an alpha channel.
    """
    # Remove batch dimension if present
    if masks.dim() == 4:
        # (B, N, H, W) -> (N, H, W) by removing batch dim
        masks = masks[0]
    elif masks.dim() == 3:
        # (N, H, W) - correct format
        pass
    elif masks.dim() == 2:
        # (H, W) - single mask, add dimension
        masks = masks.unsqueeze(0)
    else:
        raise ValueError(f"Unexpected mask dimensions: {masks.dim()}")

    if masks.numel() == 0:
        # No detections: fully transparent
        return np.zeros((0, 0), dtype=np.uint8)

    # Convert to numpy and handle boolean masks
    masks_np = masks.detach().cpu().numpy()
    
    # SAM3 returns boolean masks (True/False), convert to binary
    if masks_np.dtype == bool:
        binary_masks = masks_np.astype(np.uint8)
    else:
        # If they are probabilities/logits, threshold them
        if masks_np.max() > 1.0:
            # If they are logits, apply sigmoid before thresholding
            masks_np = 1.0 / (1.0 + np.exp(-masks_np))
        binary_masks = (masks_np > 0.5).astype(np.uint8)

    # Take union across all instances: (N, H, W) -> (H, W)
    union_mask = np.any(binary_masks, axis=0).astype(np.uint8)  # (H, W), {0,1}

    # Convert to 8-bit alpha matte [0, 255]
    alpha = (union_mask * 255).astype(np.uint8)
    return alpha


def process_video_frames(
    video_path: str,
    processor: Sam3Processor,
    text_prompt: str,
    output_dir: str,
):
    """
    Read a video, run SAM3 segmentation frame-by-frame using a text prompt,
    and save one 8-bit alpha matte PNG per frame.
    """
    # Check if video file exists
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_idx = 0
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        # Convert BGR (OpenCV) to RGB (PIL)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(frame_rgb)

        # Run SAM3
        inference_state = processor.set_image(image_pil)
        # Note: set_text_prompt returns the updated state dict
        inference_state = processor.set_text_prompt(
            prompt=text_prompt,
            state=inference_state,
        )

        masks = inference_state.get("masks", None)
        if masks is None:
            print(f"[Frame {frame_idx}] No 'masks' field found in output; skipping.")
            frame_idx += 1
            continue

        # Handle empty masks case
        if masks.numel() == 0:
            print(f"[Frame {frame_idx}] No detections (empty matte).")
            alpha = np.zeros((frame_rgb.shape[0], frame_rgb.shape[1]), dtype=np.uint8)
        else:
            alpha = masks_to_alpha(masks)
            # Ensure alpha has correct dimensions
            if alpha.size == 0:
                alpha = np.zeros((frame_rgb.shape[0], frame_rgb.shape[1]), dtype=np.uint8)

        # Save alpha matte as grayscale PNG
        out_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")
        alpha_img = Image.fromarray(alpha, mode="L")
        alpha_img.save(out_path)

        print(f"Saved alpha matte: {out_path}")
        frame_idx += 1

    cap.release()
    print(f"Done. Saved {frame_idx} alpha mattes to: {output_dir}")


# --------- Main Entry Point ---------

def main():
    print(f"Loading SAM3 model from: {CHECKPOINT_PATH}")
    _, processor = load_sam3_model(CHECKPOINT_PATH, device=DEVICE)

    print(f"Processing video: {VIDEO_PATH}")
    process_video_frames(
        video_path=VIDEO_PATH,
        processor=processor,
        text_prompt=TEXT_PROMPT,
        output_dir=OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()