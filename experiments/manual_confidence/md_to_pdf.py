#!/usr/bin/env python3
"""
Script to merge markdown files and images into a PDF report.

Usage:
    python md_to_pdf.py --path experiments/results_vehicle/doc_SAMPLEVIN00000002_Bon\ Picking

The script expects a directory containing:
    - 01_payload_info.md
    - 02_api_response.md (omitted)
    - 03_table_confidence.md
    - 04_per_token_confidence.md
    - 05_comprehensive_analysis.md
    - 05_comprehensive_analysis.png
    - 06_hesitation_analysis.png
"""

import argparse
import os
import re
import sys
from pathlib import Path

try:
    import markdown
    from weasyprint import HTML, CSS
    from weasyprint.text.fonts import FontConfiguration
except ImportError:
    print("Installing required packages...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "markdown", "weasyprint", "pygments"])
    import markdown
    from weasyprint import HTML, CSS
    from weasyprint.text.fonts import FontConfiguration


def extract_document_name(path: str) -> str:
    """Extract document name from path by stripping 'doc_' prefix."""
    folder_name = os.path.basename(path.rstrip(os.sep))
    if folder_name.startswith("doc_"):
        return folder_name[4:]  # Remove 'doc_' prefix
    return folder_name


def extract_expected_output(content: str) -> str:
    """Extract only the Expected Output section from 01_payload_info.md."""
    # Find the Expected Output section
    match = re.search(r'## Expected Output\s*\n```json\n(.*?)\n```', content, re.DOTALL)
    if match:
        json_content = match.group(1)
        # Pretty print the JSON
        try:
            import json
            parsed = json.loads(json_content)
            pretty_json = json.dumps(parsed, indent=2, ensure_ascii=False)
            return f'## Expected Output\n\n```json\n{pretty_json}\n```\n'
        except json.JSONDecodeError:
            return f'## Expected Output\n\n```json\n{json_content}\n```\n'
    return ""


def read_markdown_file(filepath: Path) -> str:
    """Read markdown file content."""
    if filepath.exists():
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    return ""


def build_combined_markdown(folder_path: Path, doc_name: str) -> str:
    """Build combined markdown content from all relevant files."""
    
    sections = []
    
    # Title section
    sections.append(f"# Document Report: {doc_name}\n\n---\n")
    
    # 01_payload_info.md - only extract Expected Output
    payload_file = folder_path / "01_payload_info.md"
    if payload_file.exists():
        content = read_markdown_file(payload_file)
        expected_output = extract_expected_output(content)
        if expected_output:
            sections.append(expected_output)
            sections.append("\n---\n\n")
    
    # Skip 02_api_response.md entirely
    
    # 03_table_confidence.md
    table_file = folder_path / "03_table_confidence.md"
    if table_file.exists():
        content = read_markdown_file(table_file)
        # Remove the first heading as we'll add our own context
        sections.append(content)
        sections.append("\n---\n\n")
    
    # 04_per_token_confidence.md
    token_file = folder_path / "04_per_token_confidence.md"
    if token_file.exists():
        content = read_markdown_file(token_file)
        sections.append(content)
        sections.append("\n---\n\n")
    
    # 05_comprehensive_analysis.md
    analysis_file = folder_path / "05_comprehensive_analysis.md"
    if analysis_file.exists():
        content = read_markdown_file(analysis_file)
        sections.append(content)
        sections.append("\n")
    
    return "\n".join(sections)


def get_css_styles() -> str:
    """Return CSS styles for the PDF."""
    return """
    @page {
        size: A4;
        margin: 1cm;
    }
    
    @page fullpage {
        size: A4;
        margin: 0;
    }
    
    body {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: 9pt;
        line-height: 1.3;
        color: #333;
    }
    
    h1 {
        color: #2c3e50;
        font-size: 14pt;
        border-bottom: 2px solid #3498db;
        padding-bottom: 5px;
        margin-top: 0;
        margin-bottom: 8px;
    }
    
    h2 {
        color: #2980b9;
        font-size: 11pt;
        margin-top: 10px;
        margin-bottom: 5px;
        border-bottom: 1px solid #bdc3c7;
        padding-bottom: 3px;
    }
    
    h3 {
        color: #34495e;
        font-size: 10pt;
        margin-top: 8px;
        margin-bottom: 4px;
    }
    
    code {
        background-color: #f4f4f4;
        padding: 1px 4px;
        border-radius: 2px;
        font-family: 'Consolas', 'Monaco', monospace;
        font-size: 8pt;
        color: #c0392b;
    }
    
    pre {
        background-color: #2d2d2d;
        color: #f8f8f2;
        padding: 8px;
        border-radius: 4px;
        overflow-x: auto;
        font-family: 'Consolas', 'Monaco', monospace;
        font-size: 8pt;
        line-height: 1.3;
        margin: 5px 0;
    }
    
    pre code {
        background-color: transparent;
        color: #f8f8f2;
        padding: 0;
    }
    
    table {
        border-collapse: collapse;
        width: 100%;
        margin: 8px 0;
        font-size: 8pt;
    }
    
    th, td {
        border: 1px solid #ddd;
        padding: 4px 6px;
        text-align: left;
    }
    
    th {
        background-color: #3498db;
        color: white;
        font-weight: bold;
    }
    
    tr:nth-child(even) {
        background-color: #f9f9f9;
    }
    
    hr {
        border: none;
        border-top: 1px solid #bdc3c7;
        margin: 8px 0;
    }
    
    ul, ol {
        margin: 5px 0;
        padding-left: 20px;
    }
    
    li {
        margin: 2px 0;
    }
    
    p {
        margin: 4px 0;
    }
    
    strong {
        color: #2c3e50;
    }
    
    blockquote {
        border-left: 3px solid #3498db;
        margin: 8px 0;
        padding: 5px 12px;
        background-color: #ecf0f1;
    }
    
    .inline-image {
        text-align: center;
        margin: 15px 0;
    }
    
    .inline-image img {
        max-width: 100%;
        max-height: 280px;
        object-fit: contain;
    }
    
    .inline-image h3 {
        margin-bottom: 8px;
    }
    
    .full-page-image {
        page: fullpage;
        page-break-before: always;
        width: 100vw;
        height: 100vh;
        display: flex;
        align-items: center;
        justify-content: center;
        box-sizing: border-box;
    }
    
    .full-page-image img {
        width: 100%;
        height: 100%;
        object-fit: contain;
    }
    
    /* JSON syntax highlighting */
    .highlight .s2, .highlight .s1 { color: #a6e22e; }  /* strings */
    .highlight .mi, .highlight .mf { color: #ae81ff; }  /* numbers */
    .highlight .kc { color: #66d9ef; }  /* constants (true, false, null) */
    .highlight .p { color: #f8f8f2; }  /* punctuation */
    """


def markdown_to_html(md_content: str) -> str:
    """Convert markdown to HTML with syntax highlighting."""
    # Use markdown extensions for tables, code highlighting, etc.
    extensions = [
        'tables',
        'fenced_code',
        'codehilite',
        'nl2br',
        'sane_lists'
    ]
    
    extension_configs = {
        'codehilite': {
            'css_class': 'highlight',
            'guess_lang': False,
            'use_pygments': True
        }
    }
    
    md = markdown.Markdown(extensions=extensions, extension_configs=extension_configs)
    html_content = md.convert(md_content)
    
    return html_content


def create_full_html(body_html: str, folder_path: Path, include_images: bool = True) -> str:
    """Create full HTML document with images."""
    
    # Get absolute paths for images
    img_05 = folder_path / "05_comprehensive_analysis.png"
    img_06 = folder_path / "06_hesitation_analysis.png"
    
    # Image 06 - inline after content (smaller, fits in remaining page space)
    inline_image = ""
    if include_images and img_06.exists():
        img_06_uri = img_06.as_uri()
        inline_image = f'''
        <div class="inline-image">
            <h3>Hesitation Analysis</h3>
            <img src="{img_06_uri}" alt="Hesitation Analysis">
        </div>
        '''
    
    # Image 05 - full page at the end
    full_page_image = ""
    if include_images and img_05.exists():
        img_05_uri = img_05.as_uri()
        full_page_image = f'''
        <div class="full-page-image">
            <img src="{img_05_uri}" alt="Comprehensive Analysis">
        </div>
        '''
    
    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <style>
        {get_css_styles()}
    </style>
</head>
<body>
    {body_html}
    {inline_image}
    {full_page_image}
</body>
</html>
"""
    return html


def generate_pdf(folder_path: Path, output_path: Path = None):
    """Generate PDF from the folder contents."""
    
    # Get document name
    doc_name = extract_document_name(str(folder_path))
    print(f"Generating PDF for: {doc_name}")
    
    # Build combined markdown
    md_content = build_combined_markdown(folder_path, doc_name)
    
    # Convert to HTML
    html_body = markdown_to_html(md_content)
    
    # Create full HTML with images
    full_html = create_full_html(html_body, folder_path)
    
    # Determine output path - default to experiments root (2 parent directories up)
    if output_path is None:
        experiments_root = folder_path.parent.parent
        output_path = experiments_root / f"{doc_name}_report.pdf"
    
    # Generate PDF
    font_config = FontConfiguration()
    html_doc = HTML(string=full_html, base_url=str(folder_path))
    
    css = CSS(string=get_css_styles(), font_config=font_config)
    
    html_doc.write_pdf(str(output_path), stylesheets=[css], font_config=font_config)
    
    print(f"PDF generated: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Merge markdown files and images into a PDF report"
    )
    parser.add_argument(
        "--path",
        required=True,
        help="Path to the document folder (e.g., experiments/results_vehicle/doc_SAMPLEVIN00000002_Bon Picking)"
    )
    parser.add_argument(
        "--output",
        help="Output PDF path (optional, defaults to <doc_name>_report.pdf in the same folder)"
    )
    
    args = parser.parse_args()
    
    # Resolve path
    folder_path = Path(args.path).resolve()
    
    if not folder_path.exists():
        print(f"Error: Path does not exist: {folder_path}")
        sys.exit(1)
    
    if not folder_path.is_dir():
        print(f"Error: Path is not a directory: {folder_path}")
        sys.exit(1)
    
    # Generate PDF
    output_path = Path(args.output) if args.output else None
    generate_pdf(folder_path, output_path)


if __name__ == "__main__":
    main()
