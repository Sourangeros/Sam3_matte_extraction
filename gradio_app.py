import os
import cv2
import torch
import numpy as np
import tempfile
from pathlib import Path
from PIL import Image
import gradio as gr

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# Global variables for model caching
_model = None
_processor = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def load_sam3_model(checkpoint_path: str = None):
    """Load SAM3 model (cached globally to avoid reloading)."""
    global _model, _processor
    
    if _model is None or _processor is None:
        print("Loading SAM3 model...")
        if checkpoint_path is None:
            checkpoint_path = "/mnt/sfs/sourang/Sam3/checkpoints/sam3.pt"
        
        _model = build_sam3_image_model(
            checkpoint_path=checkpoint_path,
            device=_device,
            eval_mode=True,
            load_from_HF=False,
        )
        _processor = Sam3Processor(_model, device=_device)
        print("Model loaded successfully!")
    
    return _model, _processor


def masks_to_alpha(masks: torch.Tensor) -> np.ndarray:
    """Convert SAM3 masks to a single alpha matte."""
    if masks.dim() == 4:
        masks = masks[0]
    elif masks.dim() == 2:
        masks = masks.unsqueeze(0)
    
    if masks.numel() == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    
    masks_np = masks.detach().cpu().numpy()
    
    if masks_np.dtype == bool:
        binary_masks = masks_np.astype(np.uint8)
    else:
        if masks_np.max() > 1.0:
            masks_np = 1.0 / (1.0 + np.exp(-masks_np))
        binary_masks = (masks_np > 0.5).astype(np.uint8)
    
    union_mask = np.any(binary_masks, axis=0).astype(np.uint8)
    alpha = (union_mask * 255).astype(np.uint8)
    return alpha


def process_video(
    video_file,
    text_prompt: str,
    progress=gr.Progress()
):
    """
    Process video and extract alpha mattes.
    Returns: output video path, gallery of sample frames
    """
    if video_file is None:
        raise gr.Error("Please upload a video file")
    
    if not text_prompt or not text_prompt.strip():
        raise gr.Error("Please enter a text prompt (e.g., 'goat', 'person', 'car')")
    
    # Load model
    model, processor = load_sam3_model()
    
    # Get video path from Gradio file object
    # Gradio Video component in v6+ returns a dict with path info
    if isinstance(video_file, dict):
        # New format: {"name": path, "data": ...}
        video_path = video_file.get('name') or video_file.get('path') or str(video_file)
    elif isinstance(video_file, str):
        video_path = video_file
    elif hasattr(video_file, 'name'):
        video_path = video_file.name
    else:
        video_path = str(video_file)
    
    # Create output directory (use a persistent temp location that Gradio can access)
    temp_dir = tempfile.mkdtemp(prefix="sam3_alpha_")
    alpha_dir = os.path.join(temp_dir, "alpha_mattes")
    os.makedirs(alpha_dir, exist_ok=True)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise gr.Error(f"Could not open video: {video_path}")
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create video writer for alpha matte video
    alpha_video_path = os.path.join(temp_dir, "alpha_matte_video.mp4")
    
    # Try multiple codecs in order of preference
    codecs_to_try = [
        ('XVID', 'XVID'),  # Xvid MPEG-4 codec - widely supported
        ('MJPG', 'MJPG'),  # Motion-JPEG codec
        ('mp4v', 'mp4v'),  # MPEG-4 codec
        ('X264', 'X264'),  # H.264 codec (if available)
    ]
    
    alpha_writer = None
    use_ffmpeg = False
    frame_list = []  # Initialize frame list for ffmpeg fallback
    
    for codec_name, fourcc_str in codecs_to_try:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        test_writer = cv2.VideoWriter(alpha_video_path, fourcc, fps, (width, height), isColor=False)
        if test_writer.isOpened():
            alpha_writer = test_writer
            print(f"Using codec: {codec_name}")
            break
        else:
            test_writer.release()
    
    # If all codecs failed, save as image sequence and use ffmpeg
    if alpha_writer is None or not alpha_writer.isOpened():
        print("Warning: OpenCV codecs not available. Will save frames and use ffmpeg.")
        use_ffmpeg = True
        alpha_writer = None
    
    frame_idx = 0
    sample_frames = []  # Store sample frames for gallery
    
    progress(0, desc="Processing frames...")
    
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(frame_rgb)
        
        # Run SAM3
        inference_state = processor.set_image(image_pil)
        inference_state = processor.set_text_prompt(
            prompt=text_prompt,
            state=inference_state,
        )
        
        masks = inference_state.get("masks", None)
        if masks is None or masks.numel() == 0:
            alpha = np.zeros((height, width), dtype=np.uint8)
        else:
            alpha = masks_to_alpha(masks)
            if alpha.size == 0:
                alpha = np.zeros((height, width), dtype=np.uint8)
        
        # Write alpha frame to video
        if use_ffmpeg:
            # Store frame for later processing with ffmpeg
            frame_list.append(alpha.copy())
        else:
            alpha_writer.write(alpha)
        
        # Save sample frames (every 30th frame or first/last few)
        # Collect frames more frequently for better display
        collect_frame = (
            frame_idx % 30 == 0 or 
            frame_idx < 5 or 
            (total_frames > 0 and frame_idx >= max(0, total_frames - 5))
        )
        
        if collect_frame:
            alpha_img = Image.fromarray(alpha, mode="L")
            # Convert to RGB for display (grayscale -> RGB)
            alpha_rgb = alpha_img.convert("RGB")
            # Return PIL Image directly (Gradio can display this)
            sample_frames.append(alpha_rgb)
        
        frame_idx += 1
        
        # Update progress
        if total_frames > 0:
            progress(frame_idx / total_frames, desc=f"Processing frame {frame_idx}/{total_frames}")
        else:
            progress(frame_idx / 100, desc=f"Processing frame {frame_idx}...")
    
    cap.release()
    
    # Close video writer if we used one
    if alpha_writer is not None:
        alpha_writer.release()
    
    # If we used frame list, create video with ffmpeg
    if use_ffmpeg:
        import subprocess
        # Save frames as temporary images
        frame_dir = os.path.join(temp_dir, "frames")
        os.makedirs(frame_dir, exist_ok=True)
        
        for idx, frame in enumerate(frame_list):
            frame_path = os.path.join(frame_dir, f"frame_{idx:06d}.png")
            cv2.imwrite(frame_path, frame)
        
        # Use ffmpeg to create video from frames
        frame_pattern = os.path.join(frame_dir, "frame_%06d.png")
        ffmpeg_cmd = [
            'ffmpeg', '-y',
            '-framerate', str(fps),
            '-i', frame_pattern,
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-crf', '23',
            alpha_video_path
        ]
        
        try:
            result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, check=True)
            print("Video created successfully with ffmpeg")
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg error: {e.stderr}")
            # Fallback: try with different codec
            ffmpeg_cmd_alt = [
                'ffmpeg', '-y',
                '-framerate', str(fps),
                '-i', frame_pattern,
                '-c:v', 'libx264',
                '-pix_fmt', 'yuv420p',
                alpha_video_path
            ]
            try:
                subprocess.run(ffmpeg_cmd_alt, capture_output=True, text=True, check=True)
            except Exception as e2:
                raise gr.Error(f"Failed to create video with ffmpeg: {str(e2)}")
        except FileNotFoundError:
            raise gr.Error("ffmpeg not found. Please install ffmpeg: apt-get install ffmpeg")
    
    # Verify video was created
    if not os.path.exists(alpha_video_path):
        raise gr.Error("Failed to create alpha matte video")
    
    # Return the video path and sample frames
    # The temp directory will persist until Gradio finishes serving the file
    # Ensure we have at least some frames to display
    if len(sample_frames) == 0:
        print("Warning: No sample frames collected. This might indicate an issue.")
        # Create a placeholder black image
        placeholder = Image.new('RGB', (width, height), color='black')
        sample_frames.append(placeholder)
    
    print(f"Returning {len(sample_frames)} sample frames for gallery display")
    return alpha_video_path, sample_frames


# Create Gradio interface
def create_interface():
    with gr.Blocks(title="SAM3 Alpha Matte Extractor") as demo:
        gr.Markdown(
            """
            # 🎬 SAM3 Alpha Matte Extractor
            
            Upload a video and extract alpha mattes using Meta's Segment Anything Model 3 (SAM3).
            
            **Instructions:**
            1. Upload a video file (MP4, AVI, MOV, etc.)
            2. Enter a text prompt describing what you want to segment (e.g., "goat", "person", "car")
            3. Click "Extract Alpha Mattes" and wait for processing
            4. Download the alpha matte video or view sample frames
            """
        )
        
        with gr.Row():
            with gr.Column():
                video_input = gr.Video(
                    label="Upload Video",
                    sources=["upload"]
                )
                text_prompt = gr.Textbox(
                    label="Text Prompt",
                    placeholder="e.g., goat, person, car, dog",
                    value="goat",
                    info="Describe what you want to segment in the video"
                )
                extract_btn = gr.Button("Extract Alpha Mattes", variant="primary", size="lg")
            
            with gr.Column():
                output_video = gr.Video(
                    label="Alpha Matte Video Output"
                )
                gallery = gr.Gallery(
                    label="Sample Alpha Matte Frames",
                    show_label=True,
                    elem_id="gallery",
                    columns=3,
                    rows=2,
                    height="auto"
                )
        
        # Example section
        gr.Markdown("### 📝 Example Prompts")
        gr.Examples(
            examples=[
                ["goat", "Segment goats in the video"],
                ["person", "Segment people"],
                ["car", "Segment cars"],
                ["dog", "Segment dogs"],
            ],
            inputs=text_prompt,
            label="Click to use example prompts"
        )
        
        # Status and info
        status_text = gr.Textbox(
            label="Status",
            value="Ready. Upload a video and click 'Extract Alpha Mattes' to start.",
            interactive=False
        )
        
        # Process button click
        extract_btn.click(
            fn=process_video,
            inputs=[video_input, text_prompt],
            outputs=[output_video, gallery],
            show_progress=True
        ).then(
            fn=lambda: "✅ Processing complete! Download the alpha matte video or view sample frames.",
            outputs=status_text
        )
    
    return demo


if __name__ == "__main__":
    # Set checkpoint path
    CHECKPOINT_PATH = "/mnt/sfs/sourang/Sam3/checkpoints/sam3.pt"
    
    # Create and launch interface
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=None,       # Auto-select available port
        share=False,            # Set to True if you want a public link
        show_error=True,
        theme=gr.themes.Soft()  # Move theme to launch()
    )