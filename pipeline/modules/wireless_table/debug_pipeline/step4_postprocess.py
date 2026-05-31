"""
Step 4: Postprocessing and Analysis
This step analyzes the final results and provides detailed diagnostics
to understand where the pipeline might have issues.
"""

import sys
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import Rectangle


class Step4PostProcess:
    def __init__(self, input_dir="debug_output/step3", output_dir="debug_output/step4"):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def analyze_cell_overlaps(self, polygons, logi_points):
        """Analyze physical and logical overlaps between cells."""
        print(f"\nAnalyzing cell overlaps...")

        overlaps = []

        # Check physical overlaps
        for i in range(len(polygons)):
            for j in range(i + 1, len(polygons)):
                # Compute IoU of bounding boxes
                box1 = polygons[i]
                box2 = polygons[j]

                # Get bounding rectangles
                x1_min, y1_min = box1.min(axis=0)
                x1_max, y1_max = box1.max(axis=0)
                x2_min, y2_min = box2.min(axis=0)
                x2_max, y2_max = box2.max(axis=0)

                # Calculate intersection
                x_overlap = max(0, min(x1_max, x2_max) - max(x1_min, x2_min))
                y_overlap = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
                intersection = x_overlap * y_overlap

                # Calculate areas
                area1 = (x1_max - x1_min) * (y1_max - y1_min)
                area2 = (x2_max - x2_min) * (y2_max - y2_min)
                union = area1 + area2 - intersection

                iou = intersection / union if union > 0 else 0

                if iou > 0.1:  # Significant overlap
                    overlaps.append(
                        {
                            "cell_i": int(i),
                            "cell_j": int(j),
                            "physical_iou": float(iou),
                            "logic_i": logi_points[i].tolist(),
                            "logic_j": logi_points[j].tolist(),
                        }
                    )

        print(f"  - Found {len(overlaps)} physical overlaps (IoU > 0.1)")

        # Check logical overlaps
        logical_conflicts = []
        grid_map = {}  # (row, col) -> [cell_indices]

        for i, logic in enumerate(logi_points):
            row_start, row_end, col_start, col_end = logic
            for r in range(row_start, row_end + 1):
                for c in range(col_start, col_end + 1):
                    key = (r, c)
                    if key not in grid_map:
                        grid_map[key] = []
                    grid_map[key].append(i)

        # Find grid positions with multiple cells
        for key, cell_ids in grid_map.items():
            if len(cell_ids) > 1:
                logical_conflicts.append(
                    {
                        "grid_position": list(key),
                        "cell_ids": cell_ids,
                        "count": len(cell_ids),
                    }
                )

        print(
            f"  - Found {len(logical_conflicts)} logical conflicts (multiple cells in same grid position)"
        )

        return overlaps, logical_conflicts

    def visualize_overlaps(self, polygons, logi_points, overlaps, original_img_path):
        """Visualize cells with physical overlaps."""
        if len(overlaps) == 0:
            print("  - No overlaps to visualize")
            return

        # Load original image
        img = cv2.imread(str(original_img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        fig, ax = plt.subplots(1, 1, figsize=(15, 15))
        ax.imshow(img_rgb, alpha=0.5)

        # Draw all cells in gray
        for poly in polygons:
            patch = MplPolygon(
                poly, fill=False, edgecolor="gray", alpha=0.3, linewidth=1
            )
            ax.add_patch(patch)

        # Highlight overlapping cells
        overlap_indices = set()
        for overlap in overlaps[:20]:  # Show first 20
            overlap_indices.add(overlap["cell_i"])
            overlap_indices.add(overlap["cell_j"])

        for idx in overlap_indices:
            poly = polygons[idx]
            patch = MplPolygon(
                poly,
                fill=True,
                facecolor="red",
                edgecolor="red",
                alpha=0.3,
                linewidth=2,
            )
            ax.add_patch(patch)

            # Add label
            center_x = poly[:, 0].mean()
            center_y = poly[:, 1].mean()
            ax.text(
                center_x,
                center_y,
                str(idx),
                color="white",
                fontsize=8,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round", facecolor="red", alpha=0.8),
            )

        ax.set_title(f"Physical Overlaps (showing {len(overlap_indices)} cells)")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(
            self.output_dir / "physical_overlaps.png", dpi=150, bbox_inches="tight"
        )
        plt.close()

        print(f"✓ Saved: {self.output_dir / 'physical_overlaps.png'}")

    def create_cell_details_table(self, polygons, logi_points):
        """Create detailed table with all cell information."""
        print(f"\nCreating detailed cell information table...")

        details = []
        for i, (poly, logic) in enumerate(zip(polygons, logi_points)):
            # Calculate physical properties
            x_coords = poly[:, 0]
            y_coords = poly[:, 1]

            x_min, x_max = x_coords.min(), x_coords.max()
            y_min, y_max = y_coords.min(), y_coords.max()
            width = x_max - x_min
            height = y_max - y_min
            area = width * height

            # Logical properties
            row_start, row_end, col_start, col_end = logic
            row_span = row_end - row_start + 1
            col_span = col_end - col_start + 1

            details.append(
                {
                    "cell_id": i,
                    "physical": {
                        "bbox": [
                            float(x_min),
                            float(y_min),
                            float(x_max),
                            float(y_max),
                        ],
                        "width": float(width),
                        "height": float(height),
                        "area": float(area),
                        "center": [float(x_coords.mean()), float(y_coords.mean())],
                    },
                    "logical": {
                        "row_start": int(row_start),
                        "row_end": int(row_end),
                        "col_start": int(col_start),
                        "col_end": int(col_end),
                        "row_span": int(row_span),
                        "col_span": int(col_span),
                    },
                }
            )

        # Save to JSON
        with open(self.output_dir / "cell_details.json", "w") as f:
            json.dump(details, f, indent=2)

        print(f"✓ Saved: {self.output_dir / 'cell_details.json'}")

        # Create summary statistics
        areas = [d["physical"]["area"] for d in details]
        widths = [d["physical"]["width"] for d in details]
        heights = [d["physical"]["height"] for d in details]

        stats = {
            "num_cells": len(details),
            "physical_stats": {
                "area": {
                    "min": float(np.min(areas)),
                    "max": float(np.max(areas)),
                    "mean": float(np.mean(areas)),
                },
                "width": {
                    "min": float(np.min(widths)),
                    "max": float(np.max(widths)),
                    "mean": float(np.mean(widths)),
                },
                "height": {
                    "min": float(np.min(heights)),
                    "max": float(np.max(heights)),
                    "mean": float(np.mean(heights)),
                },
            },
        }

        print(f"\nCell Statistics:")
        print(
            f"  - Area: min={stats['physical_stats']['area']['min']:.1f}, "
            f"max={stats['physical_stats']['area']['max']:.1f}, "
            f"mean={stats['physical_stats']['area']['mean']:.1f}"
        )
        print(
            f"  - Width: min={stats['physical_stats']['width']['min']:.1f}, "
            f"max={stats['physical_stats']['width']['max']:.1f}, "
            f"mean={stats['physical_stats']['width']['mean']:.1f}"
        )
        print(
            f"  - Height: min={stats['physical_stats']['height']['min']:.1f}, "
            f"max={stats['physical_stats']['height']['max']:.1f}, "
            f"mean={stats['physical_stats']['height']['mean']:.1f}"
        )

        return details, stats

    def visualize_cell_size_distribution(self, details):
        """Visualize distribution of cell sizes."""
        areas = [d["physical"]["area"] for d in details]
        widths = [d["physical"]["width"] for d in details]
        heights = [d["physical"]["height"] for d in details]

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        axes[0].hist(areas, bins=30, edgecolor="black")
        axes[0].set_title("Cell Area Distribution")
        axes[0].set_xlabel("Area (pixels²)")
        axes[0].set_ylabel("Count")
        axes[0].grid(alpha=0.3)

        axes[1].hist(widths, bins=30, edgecolor="black", color="orange")
        axes[1].set_title("Cell Width Distribution")
        axes[1].set_xlabel("Width (pixels)")
        axes[1].set_ylabel("Count")
        axes[1].grid(alpha=0.3)

        axes[2].hist(heights, bins=30, edgecolor="black", color="green")
        axes[2].set_title("Cell Height Distribution")
        axes[2].set_xlabel("Height (pixels)")
        axes[2].set_ylabel("Count")
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            self.output_dir / "cell_size_distribution.png", dpi=150, bbox_inches="tight"
        )
        plt.close()

        print(f"✓ Saved: {self.output_dir / 'cell_size_distribution.png'}")

    def run(self):
        """Run postprocessing and analysis."""
        print(f"\n{'='*60}")
        print("STEP 4: POSTPROCESSING AND ANALYSIS")
        print(f"{'='*60}\n")

        # Load results from step 3
        polygons = np.load(self.input_dir / "../step2/processed_detections.npz")[
            "polygons"
        ]
        logi_points = np.load(self.input_dir / "logical_points.npy")

        print(f"Loaded results:")
        print(f"  - Polygons: {polygons.shape}")
        print(f"  - Logical points: {logi_points.shape}")

        # Analyze overlaps
        overlaps, logical_conflicts = self.analyze_cell_overlaps(polygons, logi_points)

        # Save overlap analysis
        with open(self.output_dir / "overlaps.json", "w") as f:
            json.dump(
                {"physical_overlaps": overlaps, "logical_conflicts": logical_conflicts},
                f,
                indent=2,
            )
        print(f"✓ Saved: {self.output_dir / 'overlaps.json'}")

        # Visualize overlaps
        original_img = Path(__file__).parent.parent / "image.png"
        if len(overlaps) > 0:
            self.visualize_overlaps(polygons, logi_points, overlaps, original_img)

        # Create detailed cell information
        details, stats = self.create_cell_details_table(polygons, logi_points)

        # Visualize cell size distribution
        self.visualize_cell_size_distribution(details)

        # Create final summary
        summary = {
            "total_cells": len(polygons),
            "grid_size": {
                "rows": int(logi_points[:, 1].max() + 1),
                "cols": int(logi_points[:, 3].max() + 1),
            },
            "issues": {
                "physical_overlaps": len(overlaps),
                "logical_conflicts": len(logical_conflicts),
            },
            "statistics": stats,
        }

        with open(self.output_dir / "final_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"✓ Saved: {self.output_dir / 'final_summary.json'}")

        print(f"\n{'='*60}")
        print("FINAL SUMMARY")
        print(f"{'='*60}")
        print(f"Total cells detected: {summary['total_cells']}")
        print(
            f"Grid size: {summary['grid_size']['rows']} rows × {summary['grid_size']['cols']} cols"
        )
        print(f"\nIssues found:")
        print(f"  - Physical overlaps: {summary['issues']['physical_overlaps']}")
        print(f"  - Logical conflicts: {summary['issues']['logical_conflicts']}")

        print(f"\n{'='*60}")
        print("STEP 4 COMPLETE")
        print(f"{'='*60}\n")

        return summary


def main():
    """Run postprocessing step."""
    # Create postprocessor
    processor = Step4PostProcess()

    # Run postprocessing
    summary = processor.run()

    print("\nPostprocessing complete!")
    print(f"Output saved to: {processor.output_dir}")


if __name__ == "__main__":
    main()
