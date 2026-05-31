"""
Step 1: Image Preprocessing
This step loads the image and applies preprocessing transformations.
Saves intermediate results for debugging.
"""

import sys
import os
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Add package to path
sys.path.insert(0, str(Path(__file__).parent.parent / "package"))
from utils.utils_table_lore_rec import get_affine_transform_upper_left


class Step1Preprocessor:
    def __init__(self, output_dir="debug_output/step1"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Model parameters
        self.mean = np.array([0.408, 0.447, 0.470], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.289, 0.274, 0.278], dtype=np.float32).reshape(1, 1, 3)
        self.inp_h = 768
        self.inp_w = 768

    def preprocess(self, img_path):
        """
        Preprocess image for LORE model inference.

        Args:
            img_path: Path to input image

        Returns:
            dict: Contains preprocessed image and metadata
        """
        print(f"\n{'='*60}")
        print("STEP 1: IMAGE PREPROCESSING")
        print(f"{'='*60}\n")

        # Load image
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Failed to load image from {img_path}")

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        height, width = img.shape[:2]

        print(f"Original Image Shape: {img.shape}")
        print(f"  - Height: {height}")
        print(f"  - Width: {width}")
        print(f"  - Channels: {img.shape[2]}")

        # Save original image
        plt.figure(figsize=(12, 8))
        plt.imshow(img_rgb)
        plt.title(f"Original Image ({width}x{height})")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(
            self.output_dir / "1_original_image.png", dpi=150, bbox_inches="tight"
        )
        plt.close()
        print(f"✓ Saved: {self.output_dir / '1_original_image.png'}")

        # Resize image (keeping aspect ratio)
        resized_image = cv2.resize(img, (width, height))  # No actual resize

        # Calculate affine transformation parameters
        c = np.array([0, 0], dtype=np.float32)  # Center
        s = max(height, width) * 1.0  # Scale

        print(f"\nAffine Transform Parameters:")
        print(f"  - Center (c): {c}")
        print(f"  - Scale (s): {s}")
        print(f"  - Target size: ({self.inp_w}, {self.inp_h})")

        # Get affine transformation matrix
        trans_input = get_affine_transform_upper_left(c, s, [self.inp_w, self.inp_h])
        print(f"\nAffine Transform Matrix:")
        print(trans_input)

        # Apply affine transformation
        inp_image = cv2.warpAffine(
            resized_image, trans_input, (self.inp_w, self.inp_h), flags=cv2.INTER_LINEAR
        )

        # Save warped image (before normalization)
        plt.figure(figsize=(10, 10))
        plt.imshow(cv2.cvtColor(inp_image, cv2.COLOR_BGR2RGB))
        plt.title(f"After Affine Warp ({self.inp_w}x{self.inp_h})")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(
            self.output_dir / "2_warped_image.png", dpi=150, bbox_inches="tight"
        )
        plt.close()
        print(f"✓ Saved: {self.output_dir / '2_warped_image.png'}")

        # Normalize image
        normalized_image = (inp_image / 255.0 - self.mean) / self.std
        normalized_image = normalized_image.astype(np.float32)

        print(f"\nNormalization:")
        print(f"  - Mean: {self.mean.flatten()}")
        print(f"  - Std: {self.std.flatten()}")
        print(f"  - Normalized shape: {normalized_image.shape}")
        print(
            f"  - Normalized range: [{normalized_image.min():.3f}, {normalized_image.max():.3f}]"
        )

        # Visualize normalized image (rescale for visualization)
        norm_vis = normalized_image.copy()
        norm_vis = (norm_vis - norm_vis.min()) / (norm_vis.max() - norm_vis.min())

        plt.figure(figsize=(10, 10))
        plt.imshow(norm_vis)
        plt.title("Normalized Image (rescaled for visualization)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(
            self.output_dir / "3_normalized_image.png", dpi=150, bbox_inches="tight"
        )
        plt.close()
        print(f"✓ Saved: {self.output_dir / '3_normalized_image.png'}")

        # Transpose to CHW format and add batch dimension
        images = normalized_image.transpose(2, 0, 1).reshape(
            1, 3, self.inp_h, self.inp_w
        )

        print(f"\nFinal Model Input:")
        print(f"  - Shape: {images.shape} (batch, channels, height, width)")
        print(f"  - Dtype: {images.dtype}")
        print(f"  - Range: [{images.min():.3f}, {images.max():.3f}]")

        # Create metadata
        meta = {
            "c": c.tolist(),
            "s": float(s),
            "out_height": self.inp_h // 4,  # 192
            "out_width": self.inp_w // 4,  # 192
            "original_height": height,
            "original_width": width,
        }

        print(f"\nMetadata:")
        print(f"  - Output feature map size: {meta['out_height']}x{meta['out_width']}")
        print(f"  - Downscale factor: 4x")

        # Save preprocessed data
        result = {"img": images, "meta": meta}

        # Save as npz for next step
        np.savez(
            self.output_dir / "preprocessed_data.npz",
            img=images,
            meta_c=np.array(meta["c"]),
            meta_s=meta["s"],
            meta_out_height=meta["out_height"],
            meta_out_width=meta["out_width"],
            meta_original_height=meta["original_height"],
            meta_original_width=meta["original_width"],
        )
        print(f"✓ Saved: {self.output_dir / 'preprocessed_data.npz'}")

        # Save metadata as JSON
        with open(self.output_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(f"✓ Saved: {self.output_dir / 'metadata.json'}")

        print(f"\n{'='*60}")
        print("STEP 1 COMPLETE")
        print(f"{'='*60}\n")

        return result


def main():
    """Run preprocessing step."""
    # Input image path
    image_path = Path(__file__).parent.parent / "image.png"

    if not image_path.exists():
        print(f"ERROR: Image not found at {image_path}")
        return

    # Create preprocessor
    preprocessor = Step1Preprocessor()

    # Run preprocessing
    result = preprocessor.preprocess(image_path)

    print("\nPreprocessing complete!")
    print(f"Output saved to: {preprocessor.output_dir}")


if __name__ == "__main__":
    main()
