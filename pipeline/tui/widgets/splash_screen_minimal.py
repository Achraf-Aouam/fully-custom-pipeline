"""Minimalist typography splash screen for the KIE Pipeline TUI.

A refined, professional splash screen with clean typography,
subtle line animations, and elegant transitions.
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


class TypewriterTitle(Static):
    """Clean typewriter effect for the title."""

    _frame: reactive[int] = reactive(0)
    _char_index: reactive[int] = reactive(0)

    TITLE = "KIE Pipeline"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._cursor_visible = True

    def on_mount(self) -> None:
        """Start the animation."""
        self._timer = self.set_interval(0.06, self._tick)

    def _tick(self) -> None:
        """Type out the title."""
        self._frame += 1

        if self._char_index < len(self.TITLE):
            self._char_index += 1
        else:
            # Blink cursor after typing complete
            self._cursor_visible = (self._frame // 8) % 2 == 0

    def render(self) -> RenderResult:
        """Render the typewriter title."""
        text = Text()

        # Typed portion
        typed = self.TITLE[: self._char_index]
        text.append(typed, style=Style(color="#e6edf3", bold=True))

        # Cursor
        if self._char_index < len(self.TITLE) or self._cursor_visible:
            text.append("│", style=Style(color="#58a6ff"))

        return Align.center(text)


class AnimatedLine(Static):
    """A single animated horizontal line that draws itself."""

    _progress: reactive[float] = reactive(0.0)

    def __init__(self, width: int = 40, delay: float = 0.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self._width = width
        self._delay = delay
        self._started = False

    def on_mount(self) -> None:
        """Start animation after delay."""
        self.set_timer(self._delay, self._start)

    def _start(self) -> None:
        """Begin the line animation."""
        self._started = True
        self._timer = self.set_interval(0.02, self._tick)

    def _tick(self) -> None:
        """Animate the line drawing."""
        if self._progress < 1.0:
            self._progress = min(1.0, self._progress + 0.05)

    def render(self) -> RenderResult:
        """Render the animated line."""
        if not self._started:
            return Text("")

        filled = int(self._width * self._progress)

        text = Text()
        text.append("─" * filled, style=Style(color="#30363d"))
        text.append("─" * (self._width - filled), style=Style(color="#21262d"))

        return Align.center(text)


class StatusIndicator(Static):
    """Clean status indicator with animated dots."""

    _frame: reactive[int] = reactive(0)
    _status: reactive[str] = reactive("initializing")

    STATUS_MESSAGES = [
        ("initializing", "Initializing"),
        ("loading", "Loading modules"),
        ("connecting", "Establishing connection"),
        ("ready", "Ready"),
    ]

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._status_index = 0

    def on_mount(self) -> None:
        """Start animation."""
        self._timer = self.set_interval(0.08, self._tick)
        # Progress through statuses
        self.set_timer(0.5, lambda: self._set_status(1))
        self.set_timer(1.2, lambda: self._set_status(2))
        self.set_timer(2.0, lambda: self._set_status(3))

    def _set_status(self, index: int) -> None:
        """Update the status."""
        if index < len(self.STATUS_MESSAGES):
            self._status = self.STATUS_MESSAGES[index][0]

    def _tick(self) -> None:
        """Animate dots."""
        self._frame += 1

    def render(self) -> RenderResult:
        """Render the status."""
        # Find current status message
        message = next(
            (msg for key, msg in self.STATUS_MESSAGES if key == self._status), "Loading"
        )

        # Animated dots (1-3 dots cycling)
        num_dots = (self._frame // 4) % 4
        dots = "." * num_dots

        text = Text()
        text.append("  ", style=Style(color="#8b949e"))
        text.append(message, style=Style(color="#8b949e"))
        text.append(dots, style=Style(color="#484f58"))

        return Align.center(text)


class ProgressBar(Static):
    """Clean, minimal progress bar."""

    _progress: reactive[float] = reactive(0.0)

    def __init__(self, width: int = 32, **kwargs) -> None:
        super().__init__(**kwargs)
        self._width = width

    def on_mount(self) -> None:
        """Start animation."""
        self._timer = self.set_interval(0.04, self._tick)

    def _tick(self) -> None:
        """Animate progress."""
        # Smooth ease-out progress
        if self._progress < 1.0:
            remaining = 1.0 - self._progress
            self._progress += remaining * 0.08

    def render(self) -> RenderResult:
        """Render the progress bar."""
        filled = int(self._width * self._progress)

        text = Text()
        text.append("  ", style=Style(color="#8b949e"))
        text.append("┌", style=Style(color="#30363d"))
        text.append("─" * self._width, style=Style(color="#21262d"))
        text.append("┐", style=Style(color="#30363d"))
        text.append("\n")
        text.append("  ", style=Style(color="#8b949e"))
        text.append("│", style=Style(color="#30363d"))

        # Filled portion with subtle gradient
        for i in range(filled):
            intensity = 0.6 + 0.4 * (i / self._width)
            if intensity > 0.8:
                color = "#58a6ff"
            else:
                color = "#388bfd"
            text.append("━", style=Style(color=color))

        # Empty portion
        text.append(" " * (self._width - filled), style=Style(color="#21262d"))
        text.append("│", style=Style(color="#30363d"))
        text.append("\n")
        text.append("  ", style=Style(color="#8b949e"))
        text.append("└", style=Style(color="#30363d"))
        text.append("─" * self._width, style=Style(color="#21262d"))
        text.append("┘", style=Style(color="#30363d"))

        return Align.center(text)


class VersionTag(Static):
    """Subtle version tag with fade-in effect."""

    _opacity: reactive[float] = reactive(0.0)

    def on_mount(self) -> None:
        """Fade in after delay."""
        self.set_timer(1.5, self._start_fade)

    def _start_fade(self) -> None:
        """Start fading in."""
        self._timer = self.set_interval(0.05, self._fade_tick)

    def _fade_tick(self) -> None:
        """Increment opacity."""
        if self._opacity < 1.0:
            self._opacity = min(1.0, self._opacity + 0.1)
        else:
            self._timer.stop()

    def render(self) -> RenderResult:
        """Render the version tag."""
        # Map opacity to color
        if self._opacity < 0.3:
            color = "#21262d"
        elif self._opacity < 0.7:
            color = "#30363d"
        else:
            color = "#484f58"

        text = Text()
        text.append("v1.0.0", style=Style(color=color))

        return Align.center(text)


class MinimalSplashScreen(Screen):
    """Minimalist typography splash screen."""

    CSS = """
    MinimalSplashScreen {
        align: center middle;
        background: #0d1117;
    }
    
    #minimal-container {
        align: center middle;
        width: auto;
        height: auto;
    }
    
    #top-line {
        text-align: center;
        height: 1;
        margin-bottom: 1;
    }
    
    #title {
        text-align: center;
        height: 1;
        margin-bottom: 1;
    }
    
    #bottom-line {
        text-align: center;
        height: 1;
        margin-top: 1;
    }
    
    #status {
        text-align: center;
        height: 1;
        margin-top: 2;
    }
    
    #progress {
        text-align: center;
        height: 3;
        margin-top: 1;
    }
    
    #version {
        text-align: center;
        height: 1;
        margin-top: 3;
    }
    """

    def __init__(self, dismiss_callback: callable = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._dismiss_callback = dismiss_callback
        self._dismissed = False

    def compose(self) -> ComposeResult:
        """Compose the splash screen layout."""
        with Middle(id="minimal-container"):
            with Center():
                yield AnimatedLine(width=30, delay=0.0, id="top-line")
                yield TypewriterTitle(id="title")
                yield AnimatedLine(width=30, delay=0.8, id="bottom-line")
                yield StatusIndicator(id="status")
                yield ProgressBar(id="progress")
                yield VersionTag(id="version")

    def on_mount(self) -> None:
        """Set up auto-dismiss timer."""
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
