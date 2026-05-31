"""
Step 2: LORE Detect Model Inference
This step runs the LORE detect model and visualizes all intermediate outputs:
- Heatmap (cell center confidence)
- Start point coordinates
- Width/Height predictions
- Axis offsets
- Cell reference features
- Detected cell bounding boxes
"""

import sys
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import onnxruntime as ort

# Add package to path
sys.path.insert(0, str(Path(__file__).parent.parent / "package"))
from utils.utils_table_lore_rec import (
    DetProcess,
    get_affine_transform_upper_left,
)


class Step2LoreDetect:
    def __init__(
        self,
        model_path,
        input_dir="debug_output/step1",
        output_dir="debug_output/step2",
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load ONNX model
        print(f"Loading LORE Detect model from: {model_path}")
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )

        # Get model info
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]

        print(f"Model input: {self.input_name}")
        print(f"Model outputs: {self.output_names}")

        # Initialize detection processor
        self.det_process = DetProcess(K=3000, num_classes=2, scale=1.0)

    def sigmoid(self, x):
        """Apply sigmoid function."""
        return 1 / (1 + np.exp(-x))

    def visualize_heatmap(self, heatmap, name="heatmap"):
        """Visualize detection heatmap."""
        # heatmap shape: (1, 1, 192, 192)
        hm = heatmap[0, 0]  # Extract single channel

        # Apply sigmoid
        hm_sigmoid = self.sigmoid(hm)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Raw heatmap
        im1 = axes[0].imshow(hm, cmap="hot")
        axes[0].set_title(f"Raw Heatmap\nRange: [{hm.min():.3f}, {hm.max():.3f}]")
        axes[0].axis("off")
        plt.colorbar(im1, ax=axes[0])

        # Sigmoid heatmap
        im2 = axes[1].imshow(hm_sigmoid, cmap="hot")
        axes[1].set_title(
            f"After Sigmoid\nRange: [{hm_sigmoid.min():.3f}, {hm_sigmoid.max():.3f}]"
        )
        axes[1].axis("off")
        plt.colorbar(im2, ax=axes[1])

        # Thresholded heatmap
        threshold = 0.15
        hm_thresh = hm_sigmoid > threshold
        im3 = axes[2].imshow(hm_thresh, cmap="gray")
        axes[2].set_title(f"Thresholded (> {threshold})\nPeaks: {hm_thresh.sum()}")
        axes[2].axis("off")
        plt.colorbar(im3, ax=axes[2])

        plt.tight_layout()
        plt.savefig(
            self.output_dir / f"{name}_visualization.png", dpi=150, bbox_inches="tight"
        )
        plt.close()

        print(f"  Heatmap stats:")
        print(f"    - Shape: {hm.shape}")
        print(f"    - Raw range: [{hm.min():.3f}, {hm.max():.3f}]")
        print(f"    - After sigmoid: [{hm_sigmoid.min():.3f}, {hm_sigmoid.max():.3f}]")
        print(f"    - Peaks > {threshold}: {hm_thresh.sum()}")

        return hm_sigmoid

    def visualize_predictions(self, wh, st, ax, name="predictions"):
        """Visualize width/height and start point predictions."""
        # wh shape: (1, 8, 192, 192) - 8 values for 4 corner offsets
        # st shape: similar
        # ax shape: (1, 4, 192, 192) - axis features

        fig, axes = plt.subplots(2, 4, figsize=(20, 10))

        # Visualize WH channels (corner offsets)
        corner_names = ["p1_x", "p1_y", "p2_x", "p2_y", "p3_x", "p3_y", "p4_x", "p4_y"]
        for i in range(8):
            ax_idx = (i // 4, i % 4)
            channel = wh[0, i]
            im = axes[ax_idx].imshow(channel, cmap="viridis")
            axes[ax_idx].set_title(
                f"WH Channel {i} ({corner_names[i]})\n[{channel.min():.2f}, {channel.max():.2f}]"
            )
            axes[ax_idx].axis("off")
            plt.colorbar(im, ax=axes[ax_idx])

        plt.tight_layout()
        plt.savefig(
            self.output_dir / f"{name}_wh_channels.png", dpi=150, bbox_inches="tight"
        )
        plt.close()

        # Visualize AX channels (axis features)
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        for i in range(4):
            channel = ax[0, i]
            im = axes[i].imshow(channel, cmap="coolwarm")
            axes[i].set_title(
                f"AX Channel {i}\n[{channel.min():.2f}, {channel.max():.2f}]"
            )
            axes[i].axis("off")
            plt.colorbar(im, ax=axes[i])

        plt.tight_layout()
        plt.savefig(
            self.output_dir / f"{name}_ax_channels.png", dpi=150, bbox_inches="tight"
        )
        plt.close()

        print(f"  WH predictions:")
        print(f"    - Shape: {wh.shape}")
        print(f"    - Range: [{wh.min():.3f}, {wh.max():.3f}]")
        print(f"  AX predictions:")
        print(f"    - Shape: {ax.shape}")
        print(f"    - Range: [{ax.min():.3f}, {ax.max():.3f}]")

    def visualize_detected_boxes(self, boxes, original_img_path):
        """Visualize detected cell bounding boxes on original image."""
        # Load original image
        img = cv2.imread(str(original_img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        fig, ax = plt.subplots(1, 1, figsize=(15, 15))
        ax.imshow(img_rgb)

        # Draw each box
        for i, box in enumerate(boxes):
            # box shape: (4, 2) - 4 corner points
            poly = Polygon(box, fill=False, edgecolor="red", linewidth=2)
            ax.add_patch(poly)

            # Add box number at center
            center_x = box[:, 0].mean()
            center_y = box[:, 1].mean()
            ax.text(
                center_x,
                center_y,
                str(i),
                color="yellow",
                fontsize=8,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round", facecolor="red", alpha=0.5),
            )

        ax.set_title(f"Detected Cell Boxes (Total: {len(boxes)})")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(
            self.output_dir / "detected_boxes_on_image.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        print(f"  Detected boxes: {len(boxes)}")
        if len(boxes) > 0:
            print(f"  First box shape: {boxes[0].shape}")
            print(f"  First box coordinates:\n{boxes[0]}")

    def run(self):
        """Run LORE detect model inference."""
        print(f"\n{'='*60}")
        print("STEP 2: LORE DETECT MODEL INFERENCE")
        print(f"{'='*60}\n")

        # Load preprocessed data
        data = np.load(self.input_dir / "preprocessed_data.npz")
        img_input = data["img"]
        meta = {
            "c": data["meta_c"],
            "s": float(data["meta_s"]),
            "out_height": int(data["meta_out_height"]),
            "out_width": int(data["meta_out_width"]),
            "original_height": int(data["meta_original_height"]),
            "original_width": int(data["meta_original_width"]),
        }

        print(f"Loaded preprocessed data:")
        print(f"  - Input shape: {img_input.shape}")
        print(f"  - Metadata: {meta}")

        # Run inference
        print(f"\nRunning LORE Detect model inference...")
        outputs = self.session.run(self.output_names, {self.input_name: img_input})

        # Parse outputs
        hm, st, wh, ax, cr, reg = outputs

        print(f"\nModel outputs:")
        print(f"  - hm (heatmap): {hm.shape}")
        print(f"  - st (start): {st.shape}")
        print(f"  - wh (width/height): {wh.shape}")
        print(f"  - ax (axis): {ax.shape}")
        print(f"  - cr (cell reference): {cr.shape}")
        print(f"  - reg (regression): {reg.shape}")

        # Save raw outputs
        np.savez(
            self.output_dir / "raw_model_outputs.npz",
            hm=hm,
            st=st,
            wh=wh,
            ax=ax,
            cr=cr,
            reg=reg,
        )
        print(f"\n✓ Saved: {self.output_dir / 'raw_model_outputs.npz'}")

        # Visualize heatmap
        print(f"\nVisualizing heatmap...")
        hm_vis = self.visualize_heatmap(hm)
        print(f"✓ Saved: {self.output_dir / 'heatmap_visualization.png'}")

        # Visualize predictions
        print(f"\nVisualizing WH and AX predictions...")
        self.visualize_predictions(wh, st, ax)
        print(f"✓ Saved: {self.output_dir / 'predictions_wh_channels.png'}")
        print(f"✓ Saved: {self.output_dir / 'predictions_ax_channels.png'}")

        # Process detections
        print(f"\nProcessing detections...")
        det_out = {
            "hm": hm,
            "st": st,
            "wh": wh,
            "ax": ax,
            "cr": cr,
            "reg": reg,
        }

        slct_logi_feat, slct_dets_feat, slct_output_dets = self.det_process(
            det_out, meta
        )

        print(f"\nDetection processing results:")
        print(f"  - slct_logi_feat: {slct_logi_feat.shape}")
        print(f"  - slct_dets_feat: {slct_dets_feat.shape}")
        print(f"  - slct_output_dets: {slct_output_dets.shape}")

        # Reshape output dets to polygon format
        polygons = slct_output_dets.reshape(-1, 4, 2)

        print(f"\nDetected polygons: {polygons.shape}")

        # Visualize detected boxes
        print(f"\nVisualizing detected boxes...")
        original_img = Path(__file__).parent.parent / "image.png"
        self.visualize_detected_boxes(polygons, original_img)
        print(f"✓ Saved: {self.output_dir / 'detected_boxes_on_image.png'}")

        # Save processed results
        np.savez(
            self.output_dir / "processed_detections.npz",
            slct_logi_feat=slct_logi_feat,
            slct_dets_feat=slct_dets_feat,
            polygons=polygons,
        )
        print(f"✓ Saved: {self.output_dir / 'processed_detections.npz'}")

        # Save summary
        summary = {
            "num_detections": len(polygons),
            "polygon_shape": list(polygons.shape),
            "logi_feat_shape": list(slct_logi_feat.shape),
            "dets_feat_shape": list(slct_dets_feat.shape),
            "heatmap_max": float(hm_vis.max()),
            "heatmap_mean": float(hm_vis.mean()),
        }

        with open(self.output_dir / "detection_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"✓ Saved: {self.output_dir / 'detection_summary.json'}")

        print(f"\n{'='*60}")
        print("STEP 2 COMPLETE")
        print(f"{'='*60}\n")

        return {
            "polygons": polygons,
            "slct_logi_feat": slct_logi_feat,
            "slct_dets_feat": slct_dets_feat,
        }


def main():
    """Run LORE detect step."""
    # Model path
    model_path = (
        Path(__file__).parent.parent / "package" / "models" / "lore_detect.onnx"
    )

    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        return

    # Create detector
    detector = Step2LoreDetect(model_path)

    # Run detection
    result = detector.run()

    print("\nLORE Detect inference complete!")
    print(f"Output saved to: {detector.output_dir}")


if __name__ == "__main__":
    main()
