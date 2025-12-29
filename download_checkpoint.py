#!/usr/bin/env python3
"""
Script to download SAM3 checkpoint from Hugging Face.
This handles gated repo access and downloads the checkpoint file.
"""
import os
from huggingface_hub import HfApi, hf_hub_download, login
from huggingface_hub.utils import GatedRepoError

def download_sam3_checkpoint(output_dir="/mnt/sfs/sourang/Sam3/checkpoints"):
    """Download SAM3 checkpoint from Hugging Face."""
    repo_id = "facebook/sam3"
    filename = "sam3.pt"
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, filename)
    
    print(f"Attempting to download {filename} from {repo_id}...")
    print(f"Output directory: {output_dir}")
    
    try:
        # Try to download the checkpoint
        checkpoint_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=output_dir,
            force_download=True,
        )
        print(f"✓ Successfully downloaded checkpoint to: {checkpoint_path}")
        return checkpoint_path
        
    except GatedRepoError as e:
        print("\n" + "="*70)
        print("ERROR: Cannot access gated repository")
        print("="*70)
        print("\nYou need to accept the terms and conditions on Hugging Face.")
        print("\nPlease follow these steps:")
        print("1. Visit: https://huggingface.co/facebook/sam3")
        print("2. Click 'Agree and access repository'")
        print("3. Accept the terms and conditions")
        print("4. Wait a few minutes for access to be granted")
        print("5. Run this script again")
        print("\n" + "="*70)
        raise
        
    except Exception as e:
        print(f"\nError downloading checkpoint: {e}")
        print(f"\nTrying alternative method...")
        
        # Alternative: Try using the API to check access
        try:
            api = HfApi()
            repo_info = api.repo_info(repo_id=repo_id, repo_type="model")
            print(f"Repository info retrieved. Trying direct download...")
            
            # Try downloading via API
            checkpoint_path = api.hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=output_dir,
                force_download=True,
            )
            print(f"✓ Successfully downloaded checkpoint to: {checkpoint_path}")
            return checkpoint_path
            
        except Exception as e2:
            print(f"Alternative method also failed: {e2}")
            raise e


if __name__ == "__main__":
    import sys
    
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "/mnt/sfs/sourang/Sam3/checkpoints"
    
    try:
        checkpoint_path = download_sam3_checkpoint(output_dir)
        print(f"\n✓ Download complete!")
        print(f"Checkpoint saved to: {checkpoint_path}")
        print(f"\nYou can now use this path in extract_alpha_mattes.py:")
        print(f"CHECKPOINT_PATH = \"{checkpoint_path}\"")
        
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        sys.exit(1)

