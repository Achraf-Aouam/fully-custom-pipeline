"""Animated splash screen for the KIE Pipeline TUI.

This module provides a visually stunning splash screen that displays on startup
with animated "K I E" letters, color cycling, and a loading indicator.
"""

from __future__ import annotations

import math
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


# ASCII art for each letter (6 lines tall) - figlet-style block letters
LETTER_K = [
    "  ▇▇   ▇▇ ",
    "  ▇▇  ▇▇  ",
    "  ▇▇ ▇▇   ",
    "  ▇▇▇▇    ",
    "  ▇▇ ▇▇   ",
    "  ▇▇  ▇▇  ",
    "  ▇▇   ▇▇ ",
]

LETTER_I = [
    "  ▇▇▇▇▇  ",
    "    ▇▇   ",
    "    ▇▇   ",
    "    ▇▇   ",
    "    ▇▇   ",
    "    ▇▇   ",
    "  ▇▇▇▇▇  ",
]

LETTER_E = [
    "  ▇▇▇▇▇▇ ",
    "  ▇▇     ",
    "  ▇▇     ",
    "  ▇▇▇▇▇  ",
    "  ▇▇     ",
    "  ▇▇     ",
    "  ▇▇▇▇▇▇ ",
]

# Color palette for cycling (matching app theme)
COLORS = [
    "#58a6ff",  # accent-cyan
    "#79c0ff",  # lighter cyan
    "#a5d6ff",  # even lighter
    "#79c0ff",  # back
    "#58a6ff",  # accent-cyan
    "#3fb950",  # accent-green
    "#56d364",  # lighter green
    "#3fb950",  # back
]


class AnimatedTitle(Static):
    """Animated K I E title with wave wiggle and color cycling effects."""

    _frame: reactive[int] = reactive(0)
    _phase: reactive[int] = reactive(0)

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._letters = [LETTER_K, LETTER_I, LETTER_E]
        self._letter_spacing = 3  # spaces between letters

    def on_mount(self) -> None:
        """Start the animation timer."""
        self._animate_timer = self.set_interval(0.08, self._tick)

    def _tick(self) -> None:
        """Advance the animation frame."""
        self._frame = (self._frame + 1) % 16  # 16-frame cycle for smooth animation
        self._phase = (self._phase + 1) % len(COLORS)

    def _get_vertical_offset(self, letter_index: int, frame: int) -> int:
        """Calculate vertical offset for wave wiggle effect."""
        # Each letter has a phase offset for the wave
        phase_offset = letter_index * 2
        # Sine wave with amplitude of 1 (moves up/down by 1 line max)
        wave = math.sin((frame + phase_offset) * math.pi / 4)
        return int(round(wave))

    def _get_color(self, letter_index: int, phase: int) -> str:
        """Get the current color for a letter with phase offset."""
        color_index = (phase + letter_index * 2) % len(COLORS)
        return COLORS[color_index]

    def render(self) -> RenderResult:
        """Render the animated title."""
        console = Console()

        # Calculate the rendered lines
        lines: List[Text] = []

        for line_idx in range(7):  # 7 lines per letter
            line_parts: List[Text] = []

            for letter_idx, letter_art in enumerate(self._letters):
                # Get vertical offset for this letter
                v_offset = self._get_vertical_offset(letter_idx, self._frame)

                # Determine which line to show (with offset)
                adjusted_line = line_idx - v_offset

                # Get the letter line (or empty if out of bounds)
                if 0 <= adjusted_line < len(letter_art):
                    letter_line = letter_art[adjusted_line]
                else:
                    # Empty line for offset
                    letter_line = " " * len(letter_art[0])

                # Get color for this letter
                color = self._get_color(letter_idx, self._phase)

                # Create styled text for this letter part
                styled = Text(letter_line, style=Style(color=color, bold=True))
                line_parts.append(styled)

                # Add spacing between letters
                line_parts.append(Text(" " * self._letter_spacing))

            # Combine all parts for this line
            combined = Text()
            for part in line_parts:
                combined.append(part)
            lines.append(combined)

        # Create final renderable
        result = Text()
        for i, line in enumerate(lines):
            result.append(line)
            if i < len(lines) - 1:
                result.append("\n")

        return Align.center(result)


class LoadingBar(Static):
    """Animated loading progress bar."""

    _progress: reactive[int] = reactive(0)

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._max_progress = 20
        self._direction = 1

    def on_mount(self) -> None:
        """Start the loading animation."""
        self._timer = self.set_interval(0.05, self._tick)

    def _tick(self) -> None:
        """Animate the loading bar."""
        self._progress += self._direction
        if self._progress >= self._max_progress:
            self._direction = -1
        elif self._progress <= 0:
            self._direction = 1

    def render(self) -> RenderResult:
        """Render the loading bar."""
        bar_width = 24
        filled = self._progress

        # Create the bar with gradient effect
        bar = Text()
        bar.append("  [")

        for i in range(bar_width):
            if i < filled:
                # Filled portion with gradient
                if i < bar_width // 3:
                    color = "#58a6ff"
                elif i < 2 * bar_width // 3:
                    color = "#79c0ff"
                else:
                    color = "#a5d6ff"
                bar.append("█", style=Style(color=color))
            else:
                # Empty portion
                bar.append("░", style=Style(color="#30363d"))

        bar.append("]  ")
        bar.append("Loading...", style=Style(color="#8b949e"))

        return Align.center(bar)


class SubtitleText(Static):
    """Animated subtitle that fades in."""

    _opacity: reactive[float] = reactive(0.0)

    def __init__(self, text: str = "Document Intelligence Pipeline", **kwargs) -> None:
        super().__init__(**kwargs)
        self._text = text

    def on_mount(self) -> None:
        """Start fade-in animation after a delay."""
        self.set_timer(0.5, self._start_fade)

    def _start_fade(self) -> None:
        """Begin the fade-in animation."""
        self._fade_timer = self.set_interval(0.05, self._fade_tick)

    def _fade_tick(self) -> None:
        """Increment opacity for fade-in effect."""
        if self._opacity < 1.0:
            self._opacity = min(1.0, self._opacity + 0.1)
        else:
            self._fade_timer.stop()

    def render(self) -> RenderResult:
        """Render the subtitle with current opacity."""
        # Map opacity to color brightness
        base_color = "#8b949e"
        text = Text(self._text, style=Style(color=base_color))
        return Align.center(text)


class SplashScreen(Screen):
    """Splash screen shown at TUI startup with animated K I E title."""

    CSS = """
    SplashScreen {
        align: center middle;
        background: #0d1117;
    }
    
    #splash-container {
        align: center middle;
        width: auto;
        height: auto;
    }
    
    #title {
        text-align: center;
        margin-bottom: 1;
    }
    
    #subtitle {
        text-align: center;
        margin-top: 1;
        height: 1;
    }
    
    #loading {
        text-align: center;
        margin-top: 2;
        height: 1;
    }
    
    #version {
        text-align: center;
        margin-top: 3;
        color: #484f58;
    }
    """

    def __init__(self, dismiss_callback: callable = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._dismiss_callback = dismiss_callback
        self._dismissed = False

    def compose(self) -> ComposeResult:
        """Compose the splash screen layout."""
        with Middle(id="splash-container"):
            with Center():
                yield AnimatedTitle(id="title")
                yield SubtitleText(id="subtitle")
                yield LoadingBar(id="loading")
                yield Static("v1.0.0", id="version")

    def on_mount(self) -> None:
        """Set up auto-dismiss timer."""
        # Auto-dismiss after 2.5 seconds
        self.set_timer(2.5, self._auto_dismiss)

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
