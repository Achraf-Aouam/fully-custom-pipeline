"""
Table Extractor Component

Handles table structure extraction using the improved OCR + LLM method.
Based on the table_extraction_pipeline logic.
"""

import cv2
import json
import re
import os
import random
import ollama
from typing import List, Dict, Any, Optional
from pathlib import Path


class TableExtractor:
    """
    Component for extracting table structure using OCR + LLM approach.

    Note: This class NO LONGER runs OCR internally. It expects OCR results
    to be provided from the main pipeline's OCR engine (PaddleTorch).
    """

    def __init__(self, config=None):
        """
        Initialize the table extractor.

        Args:
            config: PipelineConfig instance with table extraction settings
        """
        if config is None:
            from .config import DEFAULT_CONFIG

            config = DEFAULT_CONFIG

        self.config = config
        self.llm_model = config.table_llm_model
        self.padding = 24

    def process(
        self, image_path: str, detections: List[Dict[str, Any]], output_dir: Path
    ) -> List[Dict[str, Any]]:
        """
        Process detections to extract table structure.

        Note: This method expects detections to already contain 'ocr_results'
        from the main pipeline's OCR step.

        Args:
            image_path: Path to the original image
            detections: List of detection dictionaries with 'ocr_results' key
            output_dir: Directory to save intermediate table results

        Returns:
            List of detections with table HTML added
        """
        print(f"Extracting table structure for {len(detections)} layout elements...")

        # Load the original image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")

        table_count = 0

        for i, detection in enumerate(detections):
            if detection["class"] == "table":
                try:
                    # Get OCR results that were already computed by the pipeline
                    ocr_results = detection.get("ocr_results", [])

                    # Extract table using improved method (passes OCR results)
                    html = self._extract_table_improved(
                        detection, image, output_dir, i, ocr_results
                    )
                    detection["html"] = html
                    table_count += 1
                    print(f"  Extracted table {i+1}")
                except Exception as e:
                    print(f"  Error extracting table {i+1}: {e}")
                    import traceback

                    traceback.print_exc()
                    detection["html"] = (
                        "<table><tr><td>Error extracting table</td></tr></table>"
                    )

        print(f"Extracted {table_count} tables")
        return detections

    def _extract_table_improved(
        self,
        detection: Dict[str, Any],
        image,
        output_dir: Path,
        table_id: int,
        ocr_results: Optional[List] = None,
    ) -> str:
        """
        Extract table using the improved OCR + preprocessing + LLM method.

        Args:
            detection: Table detection dictionary with bbox and optional ocr_results
            image: Full page image
            output_dir: Directory to save intermediate results
            table_id: Table identifier
            ocr_results: Optional pre-computed OCR results for this table
                         Format: [(box, (text, conf)), ...] where box is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]

        Returns:
            HTML string of the table
        """
        # Crop table region
        x0, y0, x1, y1 = [int(c) for c in detection["bbox"]]
        table_crop = image[y0:y1, x0:x1]

        # Save cropped table image
        table_image_path = output_dir / f"table_{table_id}_crop.png"
        cv2.imwrite(str(table_image_path), table_crop)

        # Use provided OCR results or get from detection
        if ocr_results is None:
            ocr_results = detection.get("ocr_results", [])

        if not ocr_results:
            # No OCR results available - return error table
            print(f"⚠️ Warning: No OCR results available for table {table_id}")
            return "<table><tr><td>No OCR data available for table extraction</td></tr></table>"

        # Convert OCR results from pipeline format to internal format
        # Pipeline format: [(box, (text, conf)), ...]
        # Internal format: [{"text": str, "confidence": float, "bbox": [x0, y0, x1, y1]}, ...]
        processed_ocr = self._convert_pipeline_ocr_results(
            ocr_results, table_crop.shape
        )

        # Save OCR results
        ocr_results_path = output_dir / f"table_{table_id}_ocr.json"
        with open(ocr_results_path, "w", encoding="utf-8") as f:
            json.dump(processed_ocr, f, indent=2, ensure_ascii=False)

        # Decide which data to use for table generation
        if self.config.table_use_processed_ocr:
            print("using processed table")
            # Preprocess OCR to table structure
            table_structure = self._preprocess_ocr_to_table(processed_ocr)

            # Save preprocessed structure
            preprocessed_path = output_dir / f"table_{table_id}_preprocessed.json"
            with open(preprocessed_path, "w", encoding="utf-8") as f:
                json.dump(table_structure, f, indent=2, ensure_ascii=False)

            # Generate HTML using preprocessed structure
            html = self._generate_table_html(table_structure)
        else:
            # Use raw OCR results directly
            print("using raw table")
            raw_ocr_path = output_dir / f"table_{table_id}_raw_ocr.json"
            with open(raw_ocr_path, "w", encoding="utf-8") as f:
                json.dump(processed_ocr, f, indent=2, ensure_ascii=False)

            # Generate HTML using raw OCR
            html = self._generate_table_html_from_raw_ocr(processed_ocr)

        # Save final HTML
        html_path = output_dir / f"table_{table_id}_final.html"
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)

        return html

    def _convert_pipeline_ocr_results(
        self, ocr_results: List, table_shape: tuple
    ) -> List[Dict]:
        """
        Convert OCR results from pipeline format to internal format.

        Pipeline format (from enhanced_core.py):
            [(box, (text, conf)), ...] where box is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]

        Internal format:
            [{"text": str, "confidence": float, "bbox": [x0, y0, x1, y1]}, ...]

        Args:
            ocr_results: OCR results in pipeline format
            table_shape: Shape of the table crop (height, width)

        Returns:
            List of dictionaries with text, confidence, and bbox
        """
        processed_results = []
        height, width = table_shape[:2]

        for item in ocr_results:
            try:
                # Extract box and text/confidence
                box, (text, conf) = item

                # Get bounding box from polygon
                x_coords = [p[0] for p in box]
                y_coords = [p[1] for p in box]

                x0 = float(min(x_coords))
                y0 = float(min(y_coords))
                x1 = float(max(x_coords))
                y1 = float(max(y_coords))

                # Clamp coordinates to image bounds
                x0 = max(0.0, min(x0, width))
                y0 = max(0.0, min(y0, height))
                x1 = max(0.0, min(x1, width))
                y1 = max(0.0, min(y1, height))

                processed_results.append(
                    {"text": text, "confidence": float(conf), "bbox": [x0, y0, x1, y1]}
                )
            except Exception as e:
                print(f"Warning: Failed to process OCR item: {e}")
                continue

        # Sort by Y coordinate (top to bottom)
        processed_results.sort(key=lambda result: result["bbox"][1])
        return processed_results

    def _process_table_ocr_results(self, ocr_results, padding=0, image_shape=None):
        """
        DEPRECATED: Legacy method for processing PaddleOCR results.
        This is kept for backwards compatibility but should not be used.
        Use _convert_pipeline_ocr_results instead.
        """
        processed_results = []
        if ocr_results and ocr_results[0]:
            results = ocr_results[0]
            for i in range(len(results["rec_texts"])):
                text = results["rec_texts"][i]
                confidence = float(results["rec_scores"][i])
                box = results["rec_polys"][i]

                # Subtract padding to get coordinates relative to original image
                x0 = float(min([p[0] for p in box])) - padding
                y0 = float(min([p[1] for p in box])) - padding
                x1 = float(max([p[0] for p in box])) - padding
                y1 = float(max([p[1] for p in box])) - padding

                # Clamp coordinates to image bounds
                if image_shape is not None:
                    height, width = image_shape[:2]
                    x0 = max(0.0, min(x0, width))
                    y0 = max(0.0, min(y0, height))
                    x1 = max(0.0, min(x1, width))
                    y1 = max(0.0, min(y1, height))

                processed_results.append(
                    {"text": text, "confidence": confidence, "bbox": [x0, y0, x1, y1]}
                )

        processed_results.sort(key=lambda result: result["bbox"][1])
        return processed_results

    def _preprocess_ocr_to_table(self, ocr_data):
        """
        Convert OCR data to clean table structure for LLM.
        Based on table_extraction_pipeline/data_preprocessing.py
        """

        # Step 1: Group by Y coordinate (same row)
        def group_by_y(items, tolerance=5):
            sorted_items = sorted(items, key=lambda x: x["bbox"][1])
            groups = []
            current_group = []
            current_y = None

            for item in sorted_items:
                y = item["bbox"][1]
                if current_y is None or abs(y - current_y) <= tolerance:
                    current_group.append(item)
                    current_y = y if current_y is None else current_y
                else:
                    if current_group:
                        # Sort by x within group
                        current_group.sort(key=lambda x: x["bbox"][0])
                        groups.append(current_group)
                    current_group = [item]
                    current_y = y

            if current_group:
                current_group.sort(key=lambda x: x["bbox"][0])
                groups.append(current_group)

            return groups

        # Step 2: Find column boundaries from X coordinates
        def find_columns(groups, min_gap=40):
            all_x = []
            for group in groups:
                for item in group:
                    all_x.append(item["bbox"][0])

            unique_x = sorted(set(all_x))
            columns = [unique_x[0]]

            for x in unique_x[1:]:
                if x - columns[-1] > min_gap:
                    columns.append(x)

            return columns

        # Step 3: Split merged values
        def split_merged_values(text):
            """Split values like '235 030,0018 % 192 724,60 192 724,60' into separate cells"""

            # Pattern 1: "235 030,0018 % 192 724,60 192 724,60"
            pattern1 = r"^([\d\s,]+?)(1[0-9]\s*%\s*)([\d\s,]+?)\s+([\d\s,]+)$"
            match = re.match(pattern1, text)
            if match:
                return [
                    match.group(1).strip(),
                    match.group(2).strip(),
                    match.group(3).strip(),
                    match.group(4).strip(),
                ]

            # Pattern 2: "32 643,00 18 % 26 767,26"
            pattern2 = r"^([\d\s,]+?)\s+(1[0-9]\s*%)\s+([\d\s,]+)$"
            match = re.match(pattern2, text)
            if match:
                return [
                    match.group(1).strip(),
                    match.group(2).strip(),
                    match.group(3).strip(),
                ]

            # Pattern 3: "18 % 1 295,60"
            pattern3 = r"^(1[0-9]\s*%)\s+([\d\s,]+)$"
            match = re.match(pattern3, text)
            if match:
                return [match.group(1).strip(), match.group(2).strip()]

            return [text]

        # Step 4: Assign items to columns
        def assign_to_column(x, columns):
            min_dist = float("inf")
            best_col = 0
            for i, col_x in enumerate(columns):
                dist = abs(x - col_x)
                if dist < min_dist:
                    min_dist = dist
                    best_col = i
            return best_col

        # Process
        groups = group_by_y(ocr_data)
        columns = find_columns(groups)

        # Separate header rows and data rows
        # Headers typically in first few rows (y < 120)
        header_rows = [g for g in groups if g[0]["bbox"][1] < 120]
        data_rows = [g for g in groups if g[0]["bbox"][1] >= 120]

        # Build column names from header rows
        col_names = [""] * len(columns)
        for group in header_rows:
            for item in group:
                col_idx = assign_to_column(item["bbox"][0], columns)
                if col_idx < len(col_names):
                    if col_names[col_idx]:
                        col_names[col_idx] += " / " + item["text"]
                    else:
                        col_names[col_idx] = item["text"]

        # Clean up column names
        col_names = [name.strip() for name in col_names if name.strip()]

        # Process data rows
        table_data = []
        for group in data_rows:
            row = [""] * len(columns)

            for item in group:
                col_idx = assign_to_column(item["bbox"][0], columns)
                splits = split_merged_values(item["text"])

                # If we split the value, spread across columns
                if len(splits) > 1:
                    for i, val in enumerate(splits):
                        if col_idx + i < len(columns):
                            row[col_idx + i] = val
                else:
                    if col_idx < len(columns):
                        row[col_idx] = item["text"]

            # Skip empty rows
            if any(cell.strip() for cell in row):
                # Check if this is a continuation of previous row (description line 2)
                if not row[0] and len(table_data) > 0 and len(row) > 2:
                    # Merge with previous row's description column
                    table_data[-1][2] = table_data[-1][2] + " " + row[2]
                else:
                    table_data.append(row)

        # Return clean structure
        return {"columns": col_names, "num_columns": len(columns), "data": table_data}

    def _generate_table_html(self, table_structure):
        """Generate HTML table using LLM with preprocessed structure."""
        # Generate cache buster (random 2-digit int) to force LLM recomputation
        cache_buster = random.randint(10, 99)

        # Create prompt from config with cache buster before table data
        prompt = self.config.table_prompt_template.format(
            table_data=f"[Cache ID: {cache_buster}]\n\n"
            + json.dumps(table_structure, indent=2, ensure_ascii=False)
        )

        try:
            print("🤖 LLM Table Generation (Preprocessed) - Streaming Response:")
            print("-" * 80)

            html_content = ""
            stream = ollama.chat(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                think=self.config.table_thinking_mode,
                options={
                    "num_predict": 20000,
                    "repeat_penalty": 1.2,
                },
                stream=True,
            )

            for chunk in stream:
                content = chunk["message"]["content"]
                print(content, end="", flush=True)
                html_content += content

            print("\n" + "-" * 80)

            html_content = (
                html_content.split("</think>", 1)[1].lstrip()
                if "</think>" in html_content
                else html_content
            )
            # Clean up the response to extract just the HTML
            html_content = html_content.strip()
            if "```html" in html_content:
                html_content = html_content.split("```html")[1].split("```")[0].strip()
            elif "<table" in html_content:
                # Extract table content
                start = html_content.find("<table")
                end = html_content.rfind("</table>") + 8
                if start != -1 and end != -1:
                    html_content = html_content[start:end]

            # Decode Unicode escape sequences
            html_content = self._decode_unicode_escapes(html_content)

            return html_content

        except Exception as e:
            print(f"Error generating table HTML with LLM: {e}")
            # Fallback to simple table generation
            return self._generate_simple_table_html(table_structure)

    def _generate_table_html_from_raw_ocr(self, raw_ocr_data):
        """Generate HTML table using LLM with raw OCR data."""
        # Generate cache buster (random 2-digit int) to force LLM recomputation
        cache_buster = random.randint(10, 99)

        # Create simplified prompt for raw OCR data
        raw_prompt = f"""You are an expert in converting OCR text detection results into HTML tables.

        You have been given raw OCR results from a table image. Each item contains:
        - text: the detected text
        - bbox: bounding box coordinates [x0, y0, x1, y1]
        - confidence: OCR confidence score

        Your task is to:
        1. Group the text elements by their vertical position (same row)
        2. Sort elements within each row by horizontal position (left to right)
        3. Create a well-structured HTML table

        ## Raw OCR Data:

        [Cache ID: {cache_buster}]

        {json.dumps(raw_ocr_data, indent=2, ensure_ascii=False)}

        ## Instructions:
        - Output ONLY the HTML table code
        - Use proper <table>, <thead>, <tbody>, <tr>, <td> tags
        - Try to identify headers vs data rows based on position
        - Handle empty cells appropriately
        - Ensure the table is properly formatted

        Generate the HTML table now:"""

        try:
            print("🤖 LLM Table Generation (Raw OCR) - Streaming Response:")
            print("-" * 80)

            html_content = ""
            stream = ollama.chat(
                model=self.llm_model,
                messages=[{"role": "user", "content": raw_prompt}],
                think=self.config.table_thinking_mode,
                options={
                    "num_predict": 20000,
                    "repeat_penalty": 1.2,
                },
                stream=True,
            )

            for chunk in stream:
                content = chunk["message"]["content"]
                print(content, end="", flush=True)
                html_content += content

            print("\n" + "-" * 80)

            html_content = (
                html_content.split("</think>", 1)[1].lstrip()
                if "</think>" in html_content
                else html_content
            )
            # Clean up the response to extract just the HTML
            html_content = html_content.strip()
            if "```html" in html_content:
                html_content = html_content.split("```html")[1].split("```")[0].strip()
            elif "<table" in html_content:
                # Extract table content
                start = html_content.find("<table")
                end = html_content.rfind("</table>") + 8
                if start != -1 and end != -1:
                    html_content = html_content[start:end]

            # Decode Unicode escape sequences
            html_content = self._decode_unicode_escapes(html_content)

            return html_content

        except Exception as e:
            print(f"Error generating table HTML from raw OCR with LLM: {e}")
            # Fallback to simple table generation from raw OCR
            return self._generate_simple_table_html_from_raw_ocr(raw_ocr_data)

    def _decode_unicode_escapes(self, text):
        """
        Decode Unicode escape sequences in text.

        Args:
            text: Text that may contain Unicode escape sequences like \\u00e9

        Returns:
            Text with Unicode escape sequences decoded to actual Unicode characters
        """
        try:
            # Use re.sub to find and replace Unicode escape sequences
            import re

            def replace_unicode_escape(match):
                # Extract the hex code from the match
                hex_code = match.group(1)
                # Convert to integer and then to Unicode character
                return chr(int(hex_code, 16))

            # Find all \uXXXX patterns and replace them
            result = re.sub(r"\\u([0-9a-fA-F]{4})", replace_unicode_escape, text)
            return result
        except Exception as e:
            print(f"Warning: Could not decode Unicode escapes: {e}")
            return text

    def _generate_simple_table_html(self, table_structure):
        """Generate simple HTML table as fallback."""
        html = ["<table>"]

        # Add header
        if table_structure.get("columns"):
            html.append("  <thead>")
            html.append("    <tr>")
            for col in table_structure["columns"]:
                # Ensure proper Unicode handling
                col_text = self._decode_unicode_escapes(str(col)) if col else ""
                html.append(f"      <th>{col_text}</th>")
            html.append("    </tr>")
            html.append("  </thead>")

        # Add body
        if table_structure.get("data"):
            html.append("  <tbody>")
            for row in table_structure["data"]:
                html.append("    <tr>")
                for cell in row:
                    # Ensure proper Unicode handling
                    cell_text = self._decode_unicode_escapes(str(cell)) if cell else ""
                    html.append(f"      <td>{cell_text}</td>")
                html.append("    </tr>")
            html.append("  </tbody>")

        html.append("</table>")
        return "\n".join(html)

    def _generate_simple_table_html_from_raw_ocr(self, raw_ocr_data):
        """Generate simple HTML table from raw OCR data as fallback."""
        if not raw_ocr_data:
            return "<table><tr><td>No OCR data available</td></tr></table>"

        # Group OCR data by Y coordinate (rows)
        tolerance = 10
        rows = []
        current_row = []
        current_y = None

        # Sort by Y coordinate first
        sorted_data = sorted(raw_ocr_data, key=lambda x: x["bbox"][1])

        for item in sorted_data:
            y = item["bbox"][1]
            if current_y is None or abs(y - current_y) <= tolerance:
                current_row.append(item)
                current_y = y if current_y is None else current_y
            else:
                if current_row:
                    # Sort current row by X coordinate
                    current_row.sort(key=lambda x: x["bbox"][0])
                    rows.append(current_row)
                current_row = [item]
                current_y = y

        # Add last row
        if current_row:
            current_row.sort(key=lambda x: x["bbox"][0])
            rows.append(current_row)

        # Generate HTML
        html = ["<table>"]

        for i, row in enumerate(rows):
            tag = "th" if i == 0 else "td"  # First row as header
            section = "thead" if i == 0 else "tbody"

            if i == 0:
                html.append("  <thead>")
            elif i == 1:
                html.append("  <tbody>")

            html.append("    <tr>")
            for item in row:
                text = self._decode_unicode_escapes(item["text"])
                html.append(f"      <{tag}>{text}</{tag}>")
            html.append("    </tr>")

            if i == 0:
                html.append("  </thead>")

        if len(rows) > 1:
            html.append("  </tbody>")
        html.append("</table>")

        return "\n".join(html)
