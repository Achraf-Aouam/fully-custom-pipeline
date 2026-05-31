"""Matrix-style splash screen for the KIE Pipeline TUI.

This module provides a cyberpunk-inspired splash screen with falling
matrix characters, glitch effects, and a digital rain aesthetic.
"""

from __future__ import annotations

import random
from typing import List

from rich.align import Align
from rich.console import Console, ConsoleOptions, RenderResult
from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Center, Middle
from textual.reactive import reactive
from textual.screen import Screen
from textual.widgets import Static


# Matrix characters (mix of katakana, numbers, and symbols)
MATRIX_CHARS = "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜﾝ0123456789@#$%&*"


class MatrixRain(Static):
    """Falling matrix rain effect."""

    _frame: reactive[int] = reactive(0)

    def __init__(self, width: int = 60, height: int = 15, **kwargs) -> None:
        super().__init__(**kwargs)
        self._width = width
        self._height = height
        # Initialize rain drops: each column has a position and speed
        self._drops: List[int] = [
            random.randint(-self._height, 0) for _ in range(width)
        ]
        self._speeds: List[int] = [random.randint(1, 3) for _ in range(width)]
        # Character grid
        self._grid: List[List[str]] = [
            [" " for _ in range(width)] for _ in range(height)
        ]

    def on_mount(self) -> None:
        """Start the animation."""
        self._timer = self.set_interval(0.08, self._tick)

    def _tick(self) -> None:
        """Advance the rain."""
        self._frame += 1
        # Update drops
        for i in range(self._width):
            self._drops[i] += self._speeds[i]
            if self._drops[i] > self._height + 5:
                self._drops[i] = random.randint(-10, -1)
                self._speeds[i] = random.randint(1, 3)
        self.refresh()

    def render(self) -> RenderResult:
        """Render the matrix rain."""
        lines: List[Text] = []

        for row in range(self._height):
            line = Text()
            for col in range(self._width):
                drop_pos = self._drops[col]
                dist = drop_pos - row

                if dist == 0:
                    # Head of the drop - bright white
                    char = random.choice(MATRIX_CHARS)
                    line.append(char, style=Style(color="#ffffff", bold=True))
                elif 0 < dist < 5:
                    # Trail - fading green
                    char = random.choice(MATRIX_CHARS)
                    brightness = 1.0 - (dist / 5)
                    if brightness > 0.7:
                        color = "#3fb950"
                    elif brightness > 0.4:
                        color = "#238636"
                    else:
                        color = "#196c2e"
                    line.append(char, style=Style(color=color))
                else:
                    line.append(" ")

            lines.append(line)

        result = Text()
        for i, line in enumerate(lines):
            result.append(line)
            if i < len(lines) - 1:
                result.append("\n")

        return Align.center(result)


class GlitchTitle(Static):
    """Title with glitch effect reveal."""

    _frame: reactive[int] = reactive(0)
    _glitch_intensity: reactive[float] = reactive(1.0)
    _revealed: reactive[int] = reactive(0)

    TITLE = "KIE PIPELINE"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._target_text = self.TITLE
        self._current_text = [" " for _ in self._target_text]

    def on_mount(self) -> None:
        """Start the glitch animation."""
        self._timer = self.set_interval(0.05, self._tick)

    def _tick(self) -> None:
        """Advance the glitch effect."""
        self._frame += 1

        # Gradually reveal characters
        if self._frame % 4 == 0 and self._revealed < len(self._target_text):
            self._revealed += 1
            self._glitch_intensity = max(0.1, self._glitch_intensity - 0.08)

        # Update current text with glitch
        for i in range(len(self._target_text)):
            if i < self._revealed:
                if random.random() < self._glitch_intensity * 0.3:
                    # Glitch to random char
                    self._current_text[i] = random.choice(MATRIX_CHARS)
                else:
                    self._current_text[i] = self._target_text[i]
            else:
                # Not yet revealed - show random or space
                if random.random() < self._glitch_intensity * 0.5:
                    self._current_text[i] = random.choice(MATRIX_CHARS)
                else:
                    self._current_text[i] = " "

        self.refresh()

    def render(self) -> RenderResult:
        """Render the glitchy title."""
        text = Text()

        for i, char in enumerate(self._current_text):
            if i < self._revealed:
                # Revealed characters with cyan/green gradient
                if i % 2 == 0:
                    color = "#58a6ff"
                else:
                    color = "#3fb950"
                text.append(char, style=Style(color=color, bold=True))
            else:
                # Glitching characters
                text.append(char, style=Style(color="#30363d"))

        return Align.center(text)


class ScanLine(Static):
    """Horizontal scan line effect."""

    _frame: reactive[int] = reactive(0)

    def on_mount(self) -> None:
        """Start animation."""
        self._timer = self.set_interval(0.03, self._tick)

    def _tick(self) -> None:
        """Advance scan line."""
        self._frame = (self._frame + 1) % 40

    def render(self) -> RenderResult:
        """Render the scan line."""
        width = 50
        line = Text()

        # Create a line that sweeps across
        scan_pos = self._frame

        for i in range(width):
            dist = abs(i - scan_pos)
            if dist == 0:
                line.append("▓", style=Style(color="#58a6ff"))
            elif dist == 1:
                line.append("▒", style=Style(color="#3fb950"))
            elif dist == 2:
                line.append("░", style=Style(color="#238636"))
            else:
                line.append("─", style=Style(color="#21262d"))

        return Align.center(line)


class SystemText(Static):
    """System status text that types out."""

    _frame: reactive[int] = reactive(0)
    _char_index: reactive[int] = reactive(0)

    MESSAGES = [
        "> Initializing neural network...",
        "> Loading document processors...",
        "> Calibrating OCR engines...",
        "> System ready.",
    ]

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._current_message_idx = 0
        self._displayed_text = ""
        self._message_complete = False
        self._wait_frames = 0

    def on_mount(self) -> None:
        """Start typing animation."""
        self._timer = self.set_interval(0.04, self._tick)

    def _tick(self) -> None:
        """Type out the message."""
        self._frame += 1

        if self._wait_frames > 0:
            self._wait_frames -= 1
            return

        current_msg = self.MESSAGES[self._current_message_idx]

        if self._char_index < len(current_msg):
            self._char_index += 1
            self._displayed_text = current_msg[: self._char_index]
        else:
            # Message complete, wait then move to next
            if not self._message_complete:
                self._message_complete = True
                self._wait_frames = 15
            else:
                self._message_complete = False
                self._current_message_idx = (self._current_message_idx + 1) % len(
                    self.MESSAGES
                )
                self._char_index = 0
                self._displayed_text = ""

        self.refresh()

    def render(self) -> RenderResult:
        """Render the typing text."""
        text = Text()
        text.append(self._displayed_text, style=Style(color="#3fb950"))

        # Blinking cursor
        if self._frame % 10 < 5:
            text.append("█", style=Style(color="#58a6ff"))
        else:
            text.append(" ", style=Style(color="#58a6ff"))

        return Align.center(text)


class MatrixSplashScreen(Screen):
    """Matrix-style splash screen with digital rain effect."""

    CSS = """
    MatrixSplashScreen {
        align: center middle;
        background: #0d1117;
    }
    
    #matrix-container {
        align: center middle;
        width: auto;
        height: auto;
    }
    
    #rain {
        text-align: center;
        height: 15;
    }
    
    #title {
        text-align: center;
        margin-top: 1;
        margin-bottom: 1;
        height: 1;
    }
    
    #scanline {
        text-align: center;
        margin-top: 1;
        height: 1;
    }
    
    #system {
        text-align: center;
        margin-top: 2;
        height: 1;
    }
    
    #version {
        text-align: center;
        margin-top: 2;
        color: #238636;
    }
    """

    def __init__(self, dismiss_callback: callable = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._dismiss_callback = dismiss_callback
        self._dismissed = False

    def compose(self) -> ComposeResult:
        """Compose the splash screen layout."""
        with Middle(id="matrix-container"):
            with Center():
                yield MatrixRain(id="rain")
                yield GlitchTitle(id="title")
                yield ScanLine(id="scanline")
                yield SystemText(id="system")
                yield Static("[ SYSTEM v1.0.0 ]", id="version")

    def on_mount(self) -> None:
        """Set up auto-dismiss timer."""
        self.set_timer(3.0, self._auto_dismiss)

    def _auto_dismiss(self) -> None:
        """Automatically dismiss the splash screen."""
        if not self._dismissed:
            self._dismissed = True
            if self._dismiss_callback:
                self._dismiss_callback()
            else:
                self.app.pop_screen()

    def dismiss(self) -> None:
        """Manually dismiss the splash screen."""
        self._auto_dismiss()
