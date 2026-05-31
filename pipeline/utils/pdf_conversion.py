from pathlib import Path
from typing import Sequence
from pdf2image import convert_from_path
import argparse


def pdf_to_images(pdf_path: str | Path, output_dir: str | Path) -> Sequence[Path]:
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pages = convert_from_path(pdf_path)
    output_paths: list[Path] = []

    for index, page in enumerate(pages, start=1):
        output_path = output_dir / f"{pdf_path.stem}_page_{index}.png"
        page.save(output_path, "PNG")
        output_paths.append(output_path)

    return output_paths


def pdf_to_numpy_images(pdf_path: str | Path) -> list:
    """Convert PDF to a list of numpy arrays (RGB) without writing to disk."""
    import numpy as np

    pdf_path = Path(pdf_path)
    pages = convert_from_path(pdf_path)
    return [np.array(page.convert("RGB")) for page in pages]


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Convert a PDF into PNG images.")
    parser.add_argument("pdf_path", help="Path to the PDF file.")
    parser.add_argument(
        "-o",
        "--output-dir",
        default="output_images",
        help="Directory for generated images.",
    )
    args = parser.parse_args()

    saved_paths = pdf_to_images(args.pdf_path, args.output_dir)
    for path in saved_paths:
        print(path)
