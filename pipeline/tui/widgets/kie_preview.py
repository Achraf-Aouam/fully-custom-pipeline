from __future__ import annotations

import json
from typing import Any, Dict, Optional

from rich.syntax import Syntax
from rich.text import Text
from textual.widgets import RichLog


class KiePreview(RichLog):
    def __init__(self, **kwargs):
        super().__init__(markup=True, wrap=True, auto_scroll=False, **kwargs)
        self.last_results: Optional[Dict[str, Any]] = None
        self.last_error: Optional[str] = None

    def load_results(self, results: Dict[str, Any]) -> None:
        self.last_results = results
        self.last_error = None
        self.clear()
        key_info = results.get("key_info") or {}
        markdown = results.get("markdown") or ""
        output_files = results.get("output_files") or []

        # ── Key Info section ──────────────────────────────────────
        self.write(Text("╭─ key_info ─────────────────────────╮", style="bold cyan"))
        formatted_json = json.dumps(key_info, indent=2, ensure_ascii=False)
        self.write(Syntax(formatted_json, "json", theme="monokai", line_numbers=False))
        self.write(Text("╰────────────────────────────────────╯", style="dim cyan"))

        # ── Files section ─────────────────────────────────────────
        if output_files:
            self.write(Text(""))
            self.write(Text("📁 Files", style="bold yellow"))
            for f in output_files:
                self.write(Text(f"   {f}", style="dim"))

        # ── Markdown section ──────────────────────────────────────
        if markdown:
            self.write(Text(""))
            self.write(Text("📝 Markdown", style="bold yellow"))
            self.write(Text(markdown))

        self.scroll_home(animate=False)

    def show_message(self, message: str) -> None:
        self.last_results = None
        self.last_error = message
        self.clear()
        self.write(Text(message))
        self.scroll_home(animate=False)
