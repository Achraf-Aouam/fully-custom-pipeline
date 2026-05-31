"""
Main Pipeline Orchestrator
This script runs all steps of the wireless table recognition pipeline
in sequence with proper error handling and summary reporting.
"""

import sys
from pathlib import Path
import time
import traceback

# Import all step modules
from step1_preprocess import Step1Preprocessor
from step2_lore_detect import Step2LoreDetect
from step3_lore_process import Step3LoreProcess
from step4_postprocess import Step4PostProcess


def print_header(text):
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70 + "\n")


def print_step_result(step_num, step_name, success, duration, error=None):
    """Print step result summary."""
    status = "✓ SUCCESS" if success else "✗ FAILED"
    print(f"\nStep {step_num}: {step_name}")
    print(f"  Status: {status}")
    print(f"  Duration: {duration:.2f}s")
    if error:
        print(f"  Error: {error}")


class PipelineOrchestrator:
    def __init__(self, image_path, model_dir, output_base_dir="debug_output"):
        self.image_path = Path(image_path)
        self.model_dir = Path(model_dir)
        self.output_base_dir = Path(output_base_dir)

        # Validate inputs
        if not self.image_path.exists():
            raise FileNotFoundError(f"Image not found: {self.image_path}")

        self.lore_detect_model = self.model_dir / "lore_detect.onnx"
        self.lore_process_model = self.model_dir / "lore_process.onnx"

        if not self.lore_detect_model.exists():
            raise FileNotFoundError(
                f"LORE Detect model not found: {self.lore_detect_model}"
            )
        if not self.lore_process_model.exists():
            raise FileNotFoundError(
                f"LORE Process model not found: {self.lore_process_model}"
            )

        # Track results
        self.results = {}
        self.step_durations = {}
        self.step_statuses = {}

    def run_step1_preprocess(self):
        """Step 1: Image Preprocessing."""
        step_name = "Image Preprocessing"
        step_num = 1

        print_header(f"STEP {step_num}: {step_name}")

        start_time = time.time()
        try:
            preprocessor = Step1Preprocessor(
                output_dir=self.output_base_dir / f"step{step_num}"
            )
            result = preprocessor.preprocess(self.image_path)

            duration = time.time() - start_time
            self.results["step1"] = result
            self.step_durations[step_num] = duration
            self.step_statuses[step_num] = True

            print_step_result(step_num, step_name, True, duration)
            return True

        except Exception as e:
            duration = time.time() - start_time
            self.step_durations[step_num] = duration
            self.step_statuses[step_num] = False

            print_step_result(step_num, step_name, False, duration, str(e))
            print(f"\nTraceback:")
            traceback.print_exc()
            return False

    def run_step2_lore_detect(self):
        """Step 2: LORE Detect Model Inference."""
        step_name = "LORE Detect Model"
        step_num = 2

        print_header(f"STEP {step_num}: {step_name}")

        start_time = time.time()
        try:
            detector = Step2LoreDetect(
                model_path=self.lore_detect_model,
                input_dir=self.output_base_dir / "step1",
                output_dir=self.output_base_dir / f"step{step_num}",
            )
            result = detector.run()

            duration = time.time() - start_time
            self.results["step2"] = result
            self.step_durations[step_num] = duration
            self.step_statuses[step_num] = True

            print_step_result(step_num, step_name, True, duration)
            return True

        except Exception as e:
            duration = time.time() - start_time
            self.step_durations[step_num] = duration
            self.step_statuses[step_num] = False

            print_step_result(step_num, step_name, False, duration, str(e))
            print(f"\nTraceback:")
            traceback.print_exc()
            return False

    def run_step3_lore_process(self):
        """Step 3: LORE Process Model - Logical Grid."""
        step_name = "LORE Process Model"
        step_num = 3

        print_header(f"STEP {step_num}: {step_name}")

        start_time = time.time()
        try:
            processor = Step3LoreProcess(
                model_path=self.lore_process_model,
                input_dir=self.output_base_dir / "step2",
                output_dir=self.output_base_dir / f"step{step_num}",
            )
            result = processor.run()

            duration = time.time() - start_time
            self.results["step3"] = result
            self.step_durations[step_num] = duration
            self.step_statuses[step_num] = True

            print_step_result(step_num, step_name, True, duration)
            return True

        except Exception as e:
            duration = time.time() - start_time
            self.step_durations[step_num] = duration
            self.step_statuses[step_num] = False

            print_step_result(step_num, step_name, False, duration, str(e))
            print(f"\nTraceback:")
            traceback.print_exc()
            return False

    def run_step4_postprocess(self):
        """Step 4: Postprocessing and Analysis."""
        step_name = "Postprocessing & Analysis"
        step_num = 4

        print_header(f"STEP {step_num}: {step_name}")

        start_time = time.time()
        try:
            postprocessor = Step4PostProcess(
                input_dir=self.output_base_dir / "step3",
                output_dir=self.output_base_dir / f"step{step_num}",
            )
            result = postprocessor.run()

            duration = time.time() - start_time
            self.results["step4"] = result
            self.step_durations[step_num] = duration
            self.step_statuses[step_num] = True

            print_step_result(step_num, step_name, True, duration)
            return True

        except Exception as e:
            duration = time.time() - start_time
            self.step_durations[step_num] = duration
            self.step_statuses[step_num] = False

            print_step_result(step_num, step_name, False, duration, str(e))
            print(f"\nTraceback:")
            traceback.print_exc()
            return False

    def run_all(self):
        """Run all pipeline steps in sequence."""
        print_header("WIRELESS TABLE RECOGNITION DEBUG PIPELINE")
        print(f"Image: {self.image_path}")
        print(f"Models: {self.model_dir}")
        print(f"Output: {self.output_base_dir}")

        total_start = time.time()

        # Run each step
        steps = [
            self.run_step1_preprocess,
            self.run_step2_lore_detect,
            self.run_step3_lore_process,
            self.run_step4_postprocess,
        ]

        for i, step_func in enumerate(steps, 1):
            success = step_func()
            if not success:
                print(f"\n⚠ Pipeline stopped at step {i} due to error.")
                break

        total_duration = time.time() - total_start

        # Print final summary
        self.print_final_summary(total_duration)

    def print_final_summary(self, total_duration):
        """Print final pipeline summary."""
        print_header("PIPELINE SUMMARY")

        print("Step Results:")
        for step_num in sorted(self.step_statuses.keys()):
            status = "✓" if self.step_statuses[step_num] else "✗"
            duration = self.step_durations.get(step_num, 0)
            print(f"  Step {step_num}: {status} ({duration:.2f}s)")

        successful_steps = sum(self.step_statuses.values())
        total_steps = len(self.step_statuses)

        print(f"\nTotal Steps: {successful_steps}/{total_steps} successful")
        print(f"Total Duration: {total_duration:.2f}s")

        if successful_steps == total_steps:
            print("\n✓ Pipeline completed successfully!")
            print(f"\nAll outputs saved to: {self.output_base_dir}")
            print("\nGenerated outputs:")
            print("  - step1/: Preprocessing visualizations")
            print("  - step2/: LORE Detect model outputs and heatmaps")
            print("  - step3/: LORE Process model and logical grid")
            print("  - step4/: Final analysis and diagnostics")
        else:
            print("\n✗ Pipeline completed with errors.")
            print(
                f"Check the output directory for partial results: {self.output_base_dir}"
            )


def main():
    """Main entry point."""
    # Configuration
    base_dir = Path(__file__).parent.parent
    image_path = base_dir / "image.png"
    model_dir = base_dir / "package" / "models"
    output_dir = Path(__file__).parent / "debug_output"

    # Check prerequisites
    print("Checking prerequisites...")
    if not image_path.exists():
        print(f"ERROR: Image not found at {image_path}")
        print("Please ensure image.png exists in the wireless_table directory.")
        return

    if not model_dir.exists():
        print(f"ERROR: Model directory not found at {model_dir}")
        print("Please ensure the models are downloaded in package/models/")
        return

    # Create and run pipeline
    try:
        pipeline = PipelineOrchestrator(
            image_path=image_path, model_dir=model_dir, output_base_dir=output_dir
        )
        pipeline.run_all()

    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        traceback.print_exc()
        return


if __name__ == "__main__":
    main()
