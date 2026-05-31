"""Waveform spectrum splash screen for the KIE Pipeline TUI.

A professional, data-visualization inspired splash screen with
animated waveforms, spectrum bars, and a clean technical aesthetic.
"""

from __future__ import annotations

import math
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


class WaveformDisplay(Static):
    """Animated waveform visualization."""

    _frame: reactive[int] = reactive(0)

    def __init__(self, width: int = 50, height: int = 5, **kwargs) -> None:
        super().__init__(**kwargs)
        self._width = width
        self._height = height
        # Wave parameters
        self._frequencies = [0.3, 0.5, 0.8, 1.2]
        self._amplitudes = [1.0, 0.6, 0.4, 0.2]
        self._phases = [0.0, 0.5, 1.0, 1.5]

    def on_mount(self) -> None:
        """Start animation."""
        self._timer = self.set_interval(0.04, self._tick)

    def _tick(self) -> None:
        """Advance the waveform."""
        self._frame += 1
        # Slowly evolve phases
        for i in range(len(self._phases)):
            self._phases[i] += 0.02

    def _get_wave_value(self, x: float) -> float:
        """Calculate combined wave value at position x."""
        value = 0.0
        for freq, amp, phase in zip(self._frequencies, self._amplitudes, self._phases):
            value += amp * math.sin(freq * x + phase + self._frame * 0.1)
        return value / sum(self._amplitudes)

    def render(self) -> RenderResult:
        """Render the waveform."""
        lines: List[Text] = []
        center_y = self._height // 2

        for y in range(self._height):
            line = Text()
            for x in range(self._width):
                # Get wave value (-1 to 1)
                wave = self._get_wave_value(x * 0.2)

                # Map to y position
                wave_y = center_y + int(wave * (self._height // 2))

                # Determine character based on position
                dist = abs(y - wave_y)

                if dist == 0:
                    # On the wave line
                    char = "━"
                    color = "#58a6ff"
                elif dist == 1:
                    # Near the wave
                    char = "─"
                    color = "#388bfd"
                else:
                    # Far from wave - grid or empty
                    if x % 10 == 0 and y == center_y:
                        char = "┼"
                        color = "#21262d"
                    elif y == center_y:
                        char = "─"
                        color = "#161b22"
                    elif x % 10 == 0:
                        char = "│"
                        color = "#161b22"
                    else:
                        char = " "
                        color = "#0d1117"

                line.append(char, style=Style(color=color))

            lines.append(line)

        result = Text()
        for i, line in enumerate(lines):
            result.append(line)
            if i < len(lines) - 1:
                result.append("\n")

        return Align.center(result)


class SpectrumBars(Static):
    """Animated spectrum analyzer bars."""

    _frame: reactive[int] = reactive(0)

    def __init__(self, num_bars: int = 20, max_height: int = 6, **kwargs) -> None:
        super().__init__(**kwargs)
        self._num_bars = num_bars
        self._max_height = max_height
        # Each bar has a target and current height
        self._bar_heights = [0.0] * num_bars
        self._bar_targets = [0.0] * num_bars
        self._bar_velocities = [0.0] * num_bars

    def on_mount(self) -> None:
        """Start animation."""
        self._timer = self.set_interval(0.05, self._tick)

    def _tick(self) -> None:
        """Update bar heights with physics."""
        self._frame += 1

        for i in range(self._num_bars):
            # Randomly update targets
            if random.random() < 0.15:
                self._bar_targets[i] = random.uniform(0.2, 1.0)

            # Spring physics towards target
            diff = self._bar_targets[i] - self._bar_heights[i]
            self._bar_velocities[i] += diff * 0.3
            self._bar_velocities[i] *= 0.7  # Damping
            self._bar_heights[i] += self._bar_velocities[i]

            # Clamp
            self._bar_heights[i] = max(0.0, min(1.0, self._bar_heights[i]))

    def render(self) -> RenderResult:
        """Render the spectrum bars."""
        # Create a grid for the bars
        lines: List[Text] = []

        for row in range(self._max_height):
            line = Text()
            line.append(" ")  # Margin

            for i in range(self._num_bars):
                bar_height = int(self._bar_heights[i] * self._max_height)
                bar_row = self._max_height - row - 1

                if bar_row < bar_height:
                    # Filled portion
                    intensity = bar_row / self._max_height
                    if intensity > 0.7:
                        color = "#58a6ff"
                        char = "█"
                    elif intensity > 0.4:
                        color = "#388bfd"
                        char = "▓"
                    else:
                        color = "#1f6feb"
                        char = "▒"
                else:
                    # Empty
                    color = "#21262d"
                    char = "░"

                line.append(char, style=Style(color=color))

            lines.append(line)

        result = Text()
        for i, line in enumerate(lines):
            result.append(line)
            if i < len(lines) - 1:
                result.append("\n")

        return Align.center(result)


class DataStream(Static):
    """Flowing data stream visualization."""

    _frame: reactive[int] = reactive(0)

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._data = [0] * 40
        self._peak = 0

    def on_mount(self) -> None:
        """Start animation."""
        self._timer = self.set_interval(0.03, self._tick)

    def _tick(self) -> None:
        """Shift data and add new values."""
        self._frame += 1

        # Shift left
        self._data = self._data[1:]

        # Add new value (simulating data rate)
        if random.random() < 0.3:
            self._peak = min(1.0, self._peak + random.uniform(0.1, 0.3))
        else:
            self._peak = max(0.0, self._peak - 0.05)

        self._data.append(self._peak)

    def render(self) -> RenderResult:
        """Render the data stream."""
        text = Text()
        text.append("  DATA ", style=Style(color="#484f58"))

        for val in self._data:
            # Map value to character
            if val > 0.8:
                char = "█"
                color = "#3fb950"
            elif val > 0.5:
                char = "▓"
                color = "#58a6ff"
            elif val > 0.2:
                char = "▒"
                color = "#388bfd"
            else:
                char = "░"
                color = "#21262d"

            text.append(char, style=Style(color=color))

        text.append(" ", style=Style(color="#484f58"))

        return Align.center(text)


class MetricDisplay(Static):
    """Display metrics with animated values."""

    _frame: reactive[int] = reactive(0)

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._metrics = {
            "latency": 0.0,
            "throughput": 0.0,
            "accuracy": 0.0,
        }
        self._targets = {
            "latency": 12.5,
            "throughput": 847.0,
            "accuracy": 99.2,
        }

    def on_mount(self) -> None:
        """Start animation."""
        self._timer = self.set_interval(0.05, self._tick)

    def _tick(self) -> None:
        """Animate metrics towards targets."""
        self._frame += 1

        for key in self._metrics:
            target = self._targets[key]
            current = self._metrics[key]
            # Ease towards target
            self._metrics[key] = current + (target - current) * 0.1

    def render(self) -> RenderResult:
        """Render the metrics."""
        text = Text()

        # Latency
        text.append("  ")
        text.append("LATENCY", style=Style(color="#484f58"))
        text.append(" ")
        text.append(f"{self._metrics['latency']:.1f}", style=Style(color="#58a6ff"))
        text.append("ms", style=Style(color="#8b949e"))

        text.append("  ")
        text.append("│", style=Style(color="#30363d"))
        text.append("  ")

        # Throughput
        text.append("THROUGHPUT", style=Style(color="#484f58"))
        text.append(" ")
        text.append(f"{self._metrics['throughput']:.0f}", style=Style(color="#3fb950"))
        text.append("docs/s", style=Style(color="#8b949e"))

        text.append("  ")
        text.append("│", style=Style(color="#30363d"))
        text.append("  ")

        # Accuracy
        text.append("ACCURACY", style=Style(color="#484f58"))
        text.append(" ")
        text.append(f"{self._metrics['accuracy']:.1f}", style=Style(color="#a5d6ff"))
        text.append("%", style=Style(color="#8b949e"))

        return Align.center(text)


class LogoText(Static):
    """Simple logo text with subtle animation."""

    _frame: reactive[int] = reactive(0)
    _visible: reactive[bool] = reactive(False)

    def on_mount(self) -> None:
        """Start animation."""
        self.set_timer(0.3, self._show)
        self._timer = self.set_interval(0.08, self._tick)

    def _show(self) -> None:
        """Show the logo."""
        self._visible = True

    def _tick(self) -> None:
        """Subtle pulse animation."""
        self._frame += 1

    def render(self) -> RenderResult:
        """Render the logo."""
        if not self._visible:
            return Text("")

        # Subtle brightness pulse
        pulse = (math.sin(self._frame * 0.1) + 1) / 2
        brightness = 0.8 + pulse * 0.2

        text = Text()
        text.append("KIE", style=Style(color="#e6edf3", bold=True))
        text.append(" ", style=Style(color="#0d1117"))
        text.append("Pipeline", style=Style(color="#8b949e"))

        return Align.center(text)


class WaveformSplashScreen(Screen):
    """Waveform spectrum-style splash screen."""

    CSS = """
    WaveformSplashScreen {
        align: center middle;
        background: #0d1117;
    }
    
    #wave-container {
        align: center middle;
        width: auto;
        height: auto;
    }
    
    #logo {
        text-align: center;
        height: 1;
        margin-bottom: 2;
    }
    
    #waveform {
        text-align: center;
        height: 5;
    }
    
    #spectrum {
        text-align: center;
        height: 6;
        margin-top: 1;
    }
    
    #datastream {
        text-align: center;
        height: 1;
        margin-top: 1;
    }
    
    #metrics {
        text-align: center;
        height: 1;
        margin-top: 2;
    }
    
    #version {
        text-align: center;
        margin-top: 3;
        color: #30363d;
    }
    """

    def __init__(self, dismiss_callback: callable = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._dismiss_callback = dismiss_callback
        self._dismissed = False

    def compose(self) -> ComposeResult:
        """Compose the splash screen layout."""
        with Middle(id="wave-container"):
            with Center():
                yield LogoText(id="logo")
                yield WaveformDisplay(id="waveform")
                yield SpectrumBars(id="spectrum")
                yield DataStream(id="datastream")
                yield MetricDisplay(id="metrics")
                yield Static("v1.0.0", id="version")

    def on_mount(self) -> None:
        """Set up auto-dismiss timer."""
        self.set_timer(2.8, self._auto_dismiss)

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
