"""
Step 3: LORE Process Model - Logical Grid Prediction
This step processes the detected cells through the LORE process model
to determine their logical row/column positions in the table grid.
"""

import sys
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import onnxruntime as ort


class Step3LoreProcess:
    def __init__(
        self,
        model_path,
        input_dir="debug_output/step2",
        output_dir="debug_output/step3",
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load ONNX model
        print(f"Loading LORE Process model from: {model_path}")
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )

        # Get model info
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

        print(f"Model inputs: {self.input_names}")
        print(f"Model outputs: {self.output_names}")

    def postprocess_logic_points(self, slct_logi):
        """
        Postprocess logical coordinates.
        Fixes coordinates that are too close and rounds to integers.
        """
        print(f"\nPostprocessing logical coordinates...")

        # Make a copy
        slct_logi = slct_logi.copy()

        adjustments = 0
        for i, logic_points in enumerate(slct_logi[0]):
            # Fix row coordinates that are too close
            if abs(logic_points[0] - logic_points[1]) < 0.2:
                row = (logic_points[0] + logic_points[1]) / 2
                logic_points[0] = row
                logic_points[1] = row
                adjustments += 1

            # Fix column coordinates that are too close
            if abs(logic_points[2] - logic_points[3]) < 0.2:
                col = (logic_points[2] + logic_points[3]) / 2
                logic_points[2] = col
                logic_points[3] = col
                adjustments += 1

        print(f"  - Adjusted {adjustments} coordinate pairs (too close)")

        # Convert to integers
        logi_floor = np.floor(slct_logi)
        dev = slct_logi - logi_floor
        slct_logi = np.where(dev > 0.5, logi_floor + 1, logi_floor)

        logi_points = slct_logi[0].astype(np.int32)

        print(f"  - Final shape: {logi_points.shape}")
        print(
            f"  - Range: rows [{logi_points[:, 0].min()}, {logi_points[:, 1].max()}], "
            f"cols [{logi_points[:, 2].min()}, {logi_points[:, 3].max()}]"
        )

        return logi_points

    def visualize_raw_predictions(self, slct_logi):
        """Visualize raw logical grid predictions before postprocessing."""
        logi = slct_logi[0]  # Shape: (N, 4)

        fig, axes = plt.subplots(2, 2, figsize=(14, 14))

        # Row start
        axes[0, 0].hist(logi[:, 0], bins=50, edgecolor="black")
        axes[0, 0].set_title(
            f"Row Start Distribution\n[{logi[:, 0].min():.2f}, {logi[:, 0].max():.2f}]"
        )
        axes[0, 0].set_xlabel("Row Start")
        axes[0, 0].set_ylabel("Count")
        axes[0, 0].grid(alpha=0.3)

        # Row end
        axes[0, 1].hist(logi[:, 1], bins=50, edgecolor="black", color="orange")
        axes[0, 1].set_title(
            f"Row End Distribution\n[{logi[:, 1].min():.2f}, {logi[:, 1].max():.2f}]"
        )
        axes[0, 1].set_xlabel("Row End")
        axes[0, 1].set_ylabel("Count")
        axes[0, 1].grid(alpha=0.3)

        # Col start
        axes[1, 0].hist(logi[:, 2], bins=50, edgecolor="black", color="green")
        axes[1, 0].set_title(
            f"Col Start Distribution\n[{logi[:, 2].min():.2f}, {logi[:, 2].max():.2f}]"
        )
        axes[1, 0].set_xlabel("Col Start")
        axes[1, 0].set_ylabel("Count")
        axes[1, 0].grid(alpha=0.3)

        # Col end
        axes[1, 1].hist(logi[:, 3], bins=50, edgecolor="black", color="red")
        axes[1, 1].set_title(
            f"Col End Distribution\n[{logi[:, 3].min():.2f}, {logi[:, 3].max():.2f}]"
        )
        axes[1, 1].set_xlabel("Col End")
        axes[1, 1].set_ylabel("Count")
        axes[1, 1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            self.output_dir / "raw_logical_predictions.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        print(f"✓ Saved: {self.output_dir / 'raw_logical_predictions.png'}")

    def visualize_logical_grid(self, logi_points, polygons):
        """Visualize the logical grid structure."""
        # Get grid dimensions
        max_row = logi_points[:, 1].max()
        max_col = logi_points[:, 3].max()

        print(f"\nLogical grid dimensions: {max_row + 1} rows x {max_col + 1} cols")

        # Create grid visualization
        fig, ax = plt.subplots(1, 1, figsize=(max(12, max_col), max(12, max_row)))

        # Draw grid
        for i in range(max_row + 2):
            ax.axhline(y=i, color="lightgray", linestyle="-", linewidth=0.5)
        for j in range(max_col + 2):
            ax.axvline(x=j, color="lightgray", linestyle="-", linewidth=0.5)

        # Draw cells
        for i, (logic, poly) in enumerate(zip(logi_points, polygons)):
            row_start, row_end, col_start, col_end = logic

            # Create rectangle for this cell in logical space
            width = col_end - col_start + 1
            height = row_end - row_start + 1

            rect = Rectangle(
                (col_start, row_start),
                width,
                height,
                fill=True,
                facecolor="lightblue",
                edgecolor="blue",
                alpha=0.3,
                linewidth=2,
            )
            ax.add_patch(rect)

            # Add cell number
            center_x = col_start + width / 2
            center_y = row_start + height / 2
            ax.text(
                center_x,
                center_y,
                str(i),
                ha="center",
                va="center",
                fontsize=8,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
            )

        ax.set_xlim(-0.5, max_col + 1.5)
        ax.set_ylim(-0.5, max_row + 1.5)
        ax.invert_yaxis()  # Invert y-axis so row 0 is at top
        ax.set_xlabel("Column Index")
        ax.set_ylabel("Row Index")
        ax.set_title(f"Logical Table Grid ({max_row + 1} rows × {max_col + 1} cols)")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            self.output_dir / "logical_grid_structure.png", dpi=150, bbox_inches="tight"
        )
        plt.close()

        print(f"✓ Saved: {self.output_dir / 'logical_grid_structure.png'}")

    def visualize_grid_on_image(self, logi_points, polygons, original_img_path):
        """Overlay logical grid information on the original image."""
        # Load original image
        img = cv2.imread(str(original_img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        fig, ax = plt.subplots(1, 1, figsize=(15, 15))
        ax.imshow(img_rgb)

        # Define colors for different rows
        colors = plt.cm.tab20(np.linspace(0, 1, 20))

        # Draw polygons with row/col info
        for i, (logic, poly) in enumerate(zip(logi_points, polygons)):
            row_start, row_end, col_start, col_end = logic

            # Use color based on row
            color = colors[row_start % 20]

            # Draw polygon
            from matplotlib.patches import Polygon as MplPolygon

            patch = MplPolygon(
                poly,
                fill=True,
                facecolor=color,
                edgecolor="red",
                alpha=0.3,
                linewidth=2,
            )
            ax.add_patch(patch)

            # Add label
            center_x = poly[:, 0].mean()
            center_y = poly[:, 1].mean()
            label = f"R{row_start}"
            if row_end > row_start:
                label += f"-{row_end}"
            label += f" C{col_start}"
            if col_end > col_start:
                label += f"-{col_end}"

            ax.text(
                center_x,
                center_y,
                label,
                color="white",
                fontsize=6,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round", facecolor="black", alpha=0.7),
            )

        ax.set_title(f"Cells with Logical Grid Positions (Total: {len(polygons)})")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(
            self.output_dir / "grid_overlay_on_image.png", dpi=150, bbox_inches="tight"
        )
        plt.close()

        print(f"✓ Saved: {self.output_dir / 'grid_overlay_on_image.png'}")

    def run(self):
        """Run LORE process model inference."""
        print(f"\n{'='*60}")
        print("STEP 3: LORE PROCESS MODEL - LOGICAL GRID")
        print(f"{'='*60}\n")

        # Load detection results
        data = np.load(self.input_dir / "processed_detections.npz")
        slct_logi_feat = data["slct_logi_feat"]
        slct_dets_feat = data["slct_dets_feat"]
        polygons = data["polygons"]

        print(f"Loaded detection results:")
        print(f"  - slct_logi_feat: {slct_logi_feat.shape}")
        print(f"  - slct_dets_feat: {slct_dets_feat.shape}")
        print(f"  - polygons: {polygons.shape}")

        # Run inference
        print(f"\nRunning LORE Process model inference...")
        outputs = self.session.run(
            self.output_names,
            {
                self.input_names[0]: slct_logi_feat,
                self.input_names[1]: slct_dets_feat.astype(np.int64),
            },
        )

        # Parse outputs
        _, slct_logi = outputs

        print(f"\nModel output:")
        print(f"  - slct_logi: {slct_logi.shape}")
        print(f"  - Range: [{slct_logi.min():.3f}, {slct_logi.max():.3f}]")

        # Save raw logical predictions
        np.save(self.output_dir / "raw_logical_predictions.npy", slct_logi)
        print(f"✓ Saved: {self.output_dir / 'raw_logical_predictions.npy'}")

        # Visualize raw predictions
        print(f"\nVisualizing raw predictions...")
        self.visualize_raw_predictions(slct_logi)

        # Postprocess
        logi_points = self.postprocess_logic_points(slct_logi)

        # Save processed logical points
        np.save(self.output_dir / "logical_points.npy", logi_points)
        print(f"✓ Saved: {self.output_dir / 'logical_points.npy'}")

        # Visualize logical grid
        print(f"\nVisualizing logical grid...")
        self.visualize_logical_grid(logi_points, polygons)

        # Visualize grid overlay on image
        print(f"\nVisualizing grid overlay on original image...")
        original_img = Path(__file__).parent.parent / "image.png"
        self.visualize_grid_on_image(logi_points, polygons, original_img)

        # Create detailed summary
        summary = {
            "num_cells": len(logi_points),
            "grid_dimensions": {
                "rows": int(logi_points[:, 1].max() + 1),
                "cols": int(logi_points[:, 3].max() + 1),
            },
            "cells_per_row": {},
            "cells_per_col": {},
            "multi_row_cells": 0,
            "multi_col_cells": 0,
        }

        # Count cells per row and column
        for logic in logi_points:
            row_start, row_end, col_start, col_end = logic

            # Count multi-span cells
            if row_end > row_start:
                summary["multi_row_cells"] += 1
            if col_end > col_start:
                summary["multi_col_cells"] += 1

            # Count cells per row
            for r in range(row_start, row_end + 1):
                summary["cells_per_row"][str(r)] = (
                    summary["cells_per_row"].get(str(r), 0) + 1
                )

            # Count cells per col
            for c in range(col_start, col_end + 1):
                summary["cells_per_col"][str(c)] = (
                    summary["cells_per_col"].get(str(c), 0) + 1
                )

        with open(self.output_dir / "logical_grid_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"✓ Saved: {self.output_dir / 'logical_grid_summary.json'}")

        print(f"\nGrid Summary:")
        print(f"  - Total cells: {summary['num_cells']}")
        print(
            f"  - Grid size: {summary['grid_dimensions']['rows']} rows × {summary['grid_dimensions']['cols']} cols"
        )
        print(f"  - Multi-row cells: {summary['multi_row_cells']}")
        print(f"  - Multi-col cells: {summary['multi_col_cells']}")

        print(f"\n{'='*60}")
        print("STEP 3 COMPLETE")
        print(f"{'='*60}\n")

        return {
            "logi_points": logi_points,
            "polygons": polygons,
        }


def main():
    """Run LORE process step."""
    # Model path
    model_path = (
        Path(__file__).parent.parent / "package" / "models" / "lore_process.onnx"
    )

    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        return

    # Create processor
    processor = Step3LoreProcess(model_path)

    # Run processing
    result = processor.run()

    print("\nLORE Process inference complete!")
    print(f"Output saved to: {processor.output_dir}")


if __name__ == "__main__":
    main()
