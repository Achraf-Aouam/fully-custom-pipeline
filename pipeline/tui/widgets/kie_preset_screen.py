"""KIE Preset Creator screen for the TUI.

Allows users to create custom KIE extraction presets via either a
structured Prompt Builder or a raw Force User Prompt, and save them
to the server DB (shared) or a local JSON file (machine-only).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import (
    Button,
    Header,
    Input,
    Label,
    RadioButton,
    RadioSet,
    Static,
    TextArea,
)

LOCAL_PRESETS_PATH = Path.home() / ".pipeline_kie_presets.json"

# Default system prompt matching KeyInfoConfig default
_DEFAULT_SYSTEM_PROMPT = (
    "You are a data extraction assistant specialized in analyzing documents "
    "and extracting structured information.\n\n"
    "You must:\n"
    "- Extract only explicitly stated information from the document\n"
    "- Look beyond the small OCR typos if needed like missing whitespaces, "
    "merged text or wrong character\n"
    "- you can make minute assumptions\n"
    "- Return null for missing or uncertain fields\n"
    "- Validate extracted data according to provided rules (if any)\n"
    "- Output valid JSON in minified format (no extra whitespace)\n"
    "- Be accurate and precise in your extractions"
)


class RenderableStatic(Static):
    """Static widget with a backwards-compatible ``renderable`` accessor."""

    @property
    def renderable(self):
        return self.render()


# ── Local preset helpers ────────────────────────────────────────────


def load_local_presets() -> List[Dict[str, Any]]:
    """Load presets from the local JSON file."""
    if not LOCAL_PRESETS_PATH.exists():
        return []
    try:
        data = json.loads(LOCAL_PRESETS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return []


def save_local_preset(preset: Dict[str, Any]) -> None:
    """Append a preset to the local JSON file (upsert by name)."""
    presets = load_local_presets()
    # Replace if same name exists
    presets = [p for p in presets if p.get("name") != preset.get("name")]
    presets.append(preset)
    LOCAL_PRESETS_PATH.write_text(
        json.dumps(presets, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# ── Screen ──────────────────────────────────────────────────────────


class KiePresetScreen(Screen):
    """Full-screen view for creating a KIE extraction preset."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    CSS = """
    /* ── Palette (mirrors main app) ──────────────────────────────── */
    $bg-deep:      #0d1117;
    $bg-surface:   #161b22;
    $bg-panel:     #1c2129;
    $bg-elevated:  #21262d;
    $border-muted: #30363d;
    $accent-cyan:  #58a6ff;
    $accent-green: #3fb950;
    $accent-amber: #d29922;
    $accent-red:   #f85149;
    $text-primary: #e6edf3;
    $text-muted:   #8b949e;
    $text-dim:     #484f58;

    Screen {
        background: $bg-deep;
        color: $text-primary;
    }

    Header {
        background: $bg-surface;
        color: $accent-cyan;
        text-style: bold;
    }

    #preset-form {
        padding: 1 2;
        width: 1fr;
        height: 1fr;
    }

    .section-title {
        text-style: bold;
        color: $accent-cyan;
        margin-top: 1;
        margin-bottom: 0;
    }

    .field-label {
        color: $text-muted;
        margin-top: 1;
    }

    .optional-hint {
        color: $text-dim;
        margin-bottom: 0;
    }

    #preset-name {
        margin-bottom: 1;
    }

    #mode-selector {
        margin-bottom: 1;
        height: auto;
    }

    #dest-selector {
        margin-bottom: 1;
        height: auto;
    }

    /* ── Builder fields ────────────────────────────────────────── */
    #builder-section {
        height: auto;
    }

    .field-textarea {
        height: 6;
        margin-bottom: 1;
        background: $bg-panel;
        border: round $border-muted;
    }

    .field-textarea:focus {
        border: round $accent-cyan;
    }

    #system-prompt-area {
        height: 8;
    }

    #extraction-keys-input {
        margin-bottom: 1;
    }

    /* ── Force prompt ──────────────────────────────────────────── */
    #force-section {
        height: auto;
    }

    #force-prompt-area {
        height: 12;
        margin-bottom: 1;
        background: $bg-panel;
        border: round $border-muted;
    }

    #force-prompt-area:focus {
        border: round $accent-cyan;
    }

    /* ── Buttons bar ───────────────────────────────────────────── */
    #buttons-bar {
        height: 3;
        dock: bottom;
        padding: 0 2;
        background: $bg-surface;
    }

    #save-btn {
        width: 16;
        background: $accent-green;
        color: $bg-deep;
        text-style: bold;
        margin-right: 1;
    }

    #save-btn:hover {
        background: #56d364;
    }

    #cancel-btn {
        width: 16;
        background: $bg-elevated;
        color: $text-primary;
        border: round $border-muted;
    }

    #cancel-btn:hover {
        background: #30363d;
    }

    /* ── Error label ───────────────────────────────────────────── */
    #error-label {
        color: $accent-red;
        text-style: bold;
        margin-top: 1;
        height: auto;
    }
    """

    def __init__(
        self,
        on_saved: Optional[Callable[[], Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._on_saved = on_saved

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with VerticalScroll(id="preset-form"):
            yield Static("✦ Create KIE Preset", classes="section-title")

            yield Label("Preset Name *", classes="field-label")
            yield Input(placeholder="e.g. invoice_extractor", id="preset-name")

            # ── Mode selector ──────────────────────────────────
            yield Static("Prompt Mode", classes="section-title")
            with RadioSet(id="mode-selector"):
                yield RadioButton("🔧 Prompt Builder", value=True, id="mode-builder")
                yield RadioButton("📝 Force User Prompt", id="mode-force")

            # ── Save destination ───────────────────────────────
            yield Static("Save Destination", classes="section-title")
            with RadioSet(id="dest-selector"):
                yield RadioButton("💾 Save to DB (shared with all users)", value=True, id="dest-db")
                yield RadioButton("📂 Save to Local (this machine only)", id="dest-local")

            # ── Prompt Builder fields ──────────────────────────
            with Vertical(id="builder-section"):
                yield Label("System Prompt", classes="field-label")
                yield TextArea(
                    _DEFAULT_SYSTEM_PROMPT,
                    id="system-prompt-area",
                    classes="field-textarea",
                )

                yield Label("Extraction Keys (comma-separated)", classes="field-label")
                yield Input(
                    placeholder="e.g. invoice_number, date, total_amount, vendor_name",
                    id="extraction-keys-input",
                )

                yield Label("Validation Rules (JSON, optional)", classes="field-label")
                yield Label(
                    'e.g. {"invoice_number": "Numeric string", "date": "DD/MM/YYYY"}',
                    classes="optional-hint",
                )
                yield TextArea("{}", id="validation-rules-area", classes="field-textarea")

                yield Label("Regex Patterns (JSON, optional)", classes="field-label")
                yield Label(
                    'e.g. {"invoice_number": "\\\\b\\\\d{4,10}\\\\b"}',
                    classes="optional-hint",
                )
                yield TextArea("{}", id="regex-patterns-area", classes="field-textarea")

                yield Label("Regex Descriptions (JSON, optional)", classes="field-label")
                yield Label(
                    'e.g. {"invoice_number": "Numeric invoice identifiers"}',
                    classes="optional-hint",
                )
                yield TextArea("{}", id="regex-descriptions-area", classes="field-textarea")

            # ── Force prompt field ─────────────────────────────
            with Vertical(id="force-section"):
                yield Label("Full Prompt Template", classes="field-label")
                yield Label(
                    "Use {document_content} as placeholder for the document text",
                    classes="optional-hint",
                )
                yield TextArea(
                    "Extract the following information from this document:\n\n{document_content}",
                    id="force-prompt-area",
                )

            yield RenderableStatic("", id="error-label")

        # ── Bottom button bar ──────────────────────────────────
        with Horizontal(id="buttons-bar"):
            yield Button("💾 Save", id="save-btn")
            yield Button("← Cancel", id="cancel-btn")

    def on_mount(self) -> None:
        self.title = "Create KIE Preset"
        # Start with builder mode visible, force hidden
        self.query_one("#force-section").display = False

    def on_radio_set_changed(self, event: RadioSet.Changed) -> None:
        if event.radio_set.id == "mode-selector":
            is_builder = event.index == 0
            self.query_one("#builder-section").display = is_builder
            self.query_one("#force-section").display = not is_builder

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel-btn":
            self.action_cancel()
        elif event.button.id == "save-btn":
            self._do_save()

    def action_cancel(self) -> None:
        self.app.pop_screen()

    def _show_error(self, msg: str) -> None:
        self.query_one("#error-label", Static).update(f"✖ {msg}")

    def _clear_error(self) -> None:
        self.query_one("#error-label", Static).update("")

    def _is_builder_mode(self) -> bool:
        radio_set = self.query_one("#mode-selector", RadioSet)
        return radio_set.pressed_index == 0

    def _is_db_dest(self) -> bool:
        radio_set = self.query_one("#dest-selector", RadioSet)
        return radio_set.pressed_index == 0

    def _build_template_data(self) -> Optional[Dict[str, Any]]:
        """Validate input and build the template dict. Returns None on error."""
        self._clear_error()

        name = self.query_one("#preset-name", Input).value.strip()
        if not name:
            self._show_error("Preset name is required")
            self.query_one("#preset-name", Input).focus()
            return None

        if self._is_builder_mode():
            system_prompt = self.query_one("#system-prompt-area", TextArea).text.strip()
            keys_raw = self.query_one("#extraction-keys-input", Input).value.strip()
            extraction_keys = [
                k.strip() for k in keys_raw.split(",") if k.strip()
            ]

            # Parse optional JSON fields
            try:
                validation_rules = json.loads(
                    self.query_one("#validation-rules-area", TextArea).text.strip() or "{}"
                )
            except json.JSONDecodeError:
                self._show_error("Validation Rules is not valid JSON")
                return None

            try:
                regex_patterns = json.loads(
                    self.query_one("#regex-patterns-area", TextArea).text.strip() or "{}"
                )
            except json.JSONDecodeError:
                self._show_error("Regex Patterns is not valid JSON")
                return None

            try:
                regex_descriptions = json.loads(
                    self.query_one("#regex-descriptions-area", TextArea).text.strip() or "{}"
                )
            except json.JSONDecodeError:
                self._show_error("Regex Descriptions is not valid JSON")
                return None

            return {
                "name": name,
                "description": f"Created via TUI: {name}",
                "system_prompt": system_prompt or None,
                "extraction_keys": extraction_keys,
                "validation_rules": validation_rules,
                "regex_patterns": regex_patterns,
                "regex_descriptions": regex_descriptions,
                "force_prompt": {},
            }
        else:
            # Force prompt mode
            prompt_text = self.query_one("#force-prompt-area", TextArea).text.strip()
            if not prompt_text:
                self._show_error("Prompt template is required")
                return None

            return {
                "name": name,
                "description": f"Created via TUI (force prompt): {name}",
                "system_prompt": None,
                "extraction_keys": [],
                "validation_rules": {},
                "regex_patterns": {},
                "regex_descriptions": {},
                "force_prompt": {"user_prompt_template": prompt_text},
            }

    def _do_save(self) -> None:
        template = self._build_template_data()
        if template is None:
            return  # validation error shown

        if self._is_db_dest():
            self._save_to_db(template)
        else:
            self._save_to_local(template)

    async def _save_to_db_async(self, template: Dict[str, Any]) -> None:
        """Save preset to the server DB via the API client."""
        app = self.app
        if not hasattr(app, "api"):
            self._show_error("No API client available")
            return

        try:
            await app.api.save_template(template)
        except Exception as exc:
            self._show_error(f"API save failed: {exc}")
            return

        if self._on_saved:
            self._on_saved()
        self.app.pop_screen()

    def _save_to_db(self, template: Dict[str, Any]) -> None:
        """Launch the async save-to-DB operation."""
        self.run_worker(self._save_to_db_async(template), exclusive=True)

    def _save_to_local(self, template: Dict[str, Any]) -> None:
        """Save preset to the local JSON file."""
        try:
            save_local_preset(template)
        except Exception as exc:
            self._show_error(f"Local save failed: {exc}")
            return

        if self._on_saved:
            self._on_saved()
        self.app.pop_screen()
