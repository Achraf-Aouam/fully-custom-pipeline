
import csv
import shutil
from pathlib import Path
from typing import Dict, List, Any
import tempfile
import os

def update_csv_dynamic(csv_path: Path, doc_name: str, data: Dict[str, Any]):
    """
    Updates a CSV file dynamically with new columns from the data dictionary.
    
    Args:
        csv_path: Path to the CSV file.
        doc_name: Name of the document (value for the first column).
        data: Dictionary containing key-value pairs to log.
    
    1. Reads existing CSV headers and rows.
    2. Identifies new keys in `data` that are not in current headers.
    3. If new keys found, rewrites the CSV with extended headers, padding old rows.
    4. Appends the new row.
    """
    
    # Ensure data is flat - simplistic flatten if needed, or assume caller provides flat dict.
    # User example suggests simple KIE output which is usually flat-ish or we take top level.
    # We will assume data is the key_info dict.
    
    # 1. Read existing
    rows = []
    headers = ["document"]
    
    if csv_path.exists():
        try:
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                try:
                    existing_headers = next(reader)
                    if existing_headers:
                        headers = existing_headers
                except StopIteration:
                    pass # Empty file
                
                for row in reader:
                    # Create a dict for existing rows to easily map to new headers later
                    row_dict = {}
                    for i, val in enumerate(row):
                        if i < len(headers):
                            row_dict[headers[i]] = val
                    rows.append(row_dict)
        except Exception as e:
            print(f"Error reading CSV {csv_path}: {e}")
            # If read fails, back up and start over? Or raise?
            # Let's try to proceed as if new.
            pass

    # 2. Identify keys
    # Keys from data
    if not data:
        data = {}
        
    current_keys = set(headers)
    new_keys = []
    for k in data.keys():
        if k not in current_keys:
            new_keys.append(k)
            
    # 3. Update headers if needed
    if new_keys:
        headers.extend(new_keys)
        # We need to rewrite the file because headers changed
        rewrite_needed = True
    else:
        rewrite_needed = False
        
    # Prepare new row
    new_row_dict = {"document": doc_name}
    new_row_dict.update(data)
    rows.append(new_row_dict)
    
    # 4. Write
    # Safe write: write to temp then move
    temp_dir = csv_path.parent
    temp_fd, temp_path = tempfile.mkstemp(dir=temp_dir, text=True)
    
    try:
        with os.fdopen(temp_fd, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            
            for row_dict in rows:
                output_row = []
                for h in headers:
                    val = row_dict.get(h)
                    if val is None:
                        val = "N/A" # Default for missing
                    output_row.append(str(val))
                writer.writerow(output_row)
                
        # Replace original
        shutil.move(temp_path, csv_path)
        return True
        
    except Exception as e:
        print(f"Failed to update CSV: {e}")
        os.remove(temp_path)
        return False
