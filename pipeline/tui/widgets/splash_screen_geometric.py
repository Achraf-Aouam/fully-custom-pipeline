"""Geometric particle splash screen for the KIE Pipeline TUI.

This module provides an elegant splash screen with expanding circles,
rotating geometric patterns, and an assembling logo effect.
"""

from __future__ import annotations

import math
from typing import List, Tuple

from rich.align import Align
from rich.console import Console, ConsoleOptions, RenderResult
from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Center, Middle
from textual.reactive import reactive
from textual.screen import Screen
from textual.widgets import Static


class ExpandingRings(Static):
    """Concentric expanding rings animation."""

    _frame: reactive[int] = reactive(0)

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._num_rings = 5
        self._max_radius = 12

    def on_mount(self) -> None:
        """Start the animation."""
        self._timer = self.set_interval(0.06, self._tick)

    def _tick(self) -> None:
        """Advance the animation."""
        self._frame = (self._frame + 1) % 60

    def _draw_circle(
        self, radius: int, center_x: int, center_y: int, char: str, color: str
    ) -> List[Tuple[int, int, str, str]]:
        """Draw a circle using ASCII characters."""
        points = []
        for angle in range(0, 360, 10):
            rad = math.radians(angle)
            x = int(center_x + radius * math.cos(rad))
            y = int(
                center_y + radius * math.sin(rad) * 0.5
            )  # 0.5 for terminal aspect ratio
            points.append((x, y, char, color))
        return points

    def render(self) -> RenderResult:
        """Render the expanding rings."""
        width = 50
        height = 12
        center_x = width // 2
        center_y = height // 2

        # Create a grid
        grid: List[List[Tuple[str, str]]] = [
            [(" ", "#0d1117") for _ in range(width)] for _ in range(height)
        ]

        # Draw each ring with different phase
        colors = ["#58a6ff", "#3fb950", "#79c0ff", "#56d364", "#a5d6ff"]
        chars = ["○", "◯", "○", "◯", "○"]

        for i in range(self._num_rings):
            # Calculate radius with wave motion
            base_radius = 3 + i * 2
            wave = math.sin((self._frame + i * 12) * math.pi / 30) * 1.5
            radius = base_radius + wave

            if radius > 0:
                points = self._draw_circle(
                    int(radius), center_x, center_y, chars[i], colors[i]
                )
                for x, y, char, color in points:
                    if 0 <= x < width and 0 <= y < height:
                        grid[y][x] = (char, color)

        # Convert grid to text
        lines: List[Text] = []
        for row in grid:
            line = Text()
            for char, color in row:
                line.append(char, style=Style(color=color))
            lines.append(line)

        result = Text()
        for i, line in enumerate(lines):
            result.append(line)
            if i < len(lines) - 1:
                result.append("\n")

        return Align.center(result)


class AssemblingLogo(Static):
    """Logo that assembles from scattered pieces."""

    _frame: reactive[int] = reactive(0)
    _assembled: reactive[bool] = reactive(False)

    # Logo pieces - parts of "KIE" that will assemble
    PIECES = [
        # K pieces
        [(0, 0, "╔"), (0, 1, "║"), (0, 2, "╠"), (0, 3, "║"), (0, 4, "╚")],
        [(1, 0, "═"), (1, 1, "╗"), (1, 2, "╝"), (1, 3, "╗"), (1, 4, "╝")],
        # I pieces
        [(3, 0, "╔"), (3, 1, "║"), (3, 2, "║"), (3, 3, "║"), (3, 4, "╚")],
        [(4, 0, "═"), (4, 1, " "), (4, 2, " "), (4, 3, " "), (4, 4, "═")],
        [(5, 0, "╗"), (5, 1, "║"), (5, 2, "║"), (5, 3, "║"), (5, 4, "╝")],
        # E pieces
        [(7, 0, "╔"), (7, 1, "║"), (7, 2, "╠"), (7, 3, "║"), (7, 4, "╚")],
        [(8, 0, "══"), (8, 1, "  "), (8, 2, "══"), (8, 3, "  "), (8, 4, "══")],
    ]

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # Each piece has a starting scattered position and target position
        self._piece_positions = []
        self._piece_velocities = []

        for i, piece in enumerate(self.PIECES):
            # Random starting positions (scattered)
            start_x = (i % 3 - 1) * 15 + (hash(str(i)) % 10 - 5)
            start_y = (i // 3 - 1) * 5 + (hash(str(i + 10)) % 6 - 3)
            self._piece_positions.append([start_x, start_y])
            # Velocity towards center
            self._piece_velocities.append([0, 0])

    def on_mount(self) -> None:
        """Start the animation."""
        self._timer = self.set_interval(0.04, self._tick)

    def _tick(self) -> None:
        """Move pieces towards their target."""
        self._frame += 1

        all_assembled = True
        for i, (pos, vel) in enumerate(
            zip(self._piece_positions, self._piece_velocities)
        ):
            # Target is center (0, 0)
            dx = -pos[0] * 0.15
            dy = -pos[1] * 0.15

            # Add some oscillation early on
            if self._frame < 30:
                dx += math.sin(self._frame * 0.3 + i) * 0.5
                dy += math.cos(self._frame * 0.3 + i) * 0.3

            pos[0] += dx
            pos[1] += dy

            if abs(pos[0]) > 0.1 or abs(pos[1]) > 0.1:
                all_assembled = False

        self._assembled = all_assembled and self._frame > 40

    def render(self) -> RenderResult:
        """Render the assembling logo."""
        # Create a canvas
        width = 30
        height = 7
        grid: List[List[str]] = [[" " for _ in range(width)] for _ in range(height)]

        # Draw each piece at its current position
        for i, piece in enumerate(self.PIECES):
            offset_x = self._piece_positions[i][0]
            offset_y = self._piece_positions[i][1]

            for px, py, char in piece:
                # Calculate actual position
                ax = int(width // 2 + px + offset_x)
                ay = int(height // 2 + py + offset_y)

                if 0 <= ax < width and 0 <= ay < height:
                    grid[ay][ax] = char

        # Convert to text
        lines: List[Text] = []
        for row in grid:
            line = Text()
            for char in row:
                if char != " ":
                    color = "#58a6ff" if self._assembled else "#3fb950"
                    line.append(char, style=Style(color=color, bold=True))
                else:
                    line.append(" ")
            lines.append(line)

        result = Text()
        for i, line in enumerate(lines):
            result.append(line)
            if i < len(lines) - 1:
                result.append("\n")

        return Align.center(result)


class ParticleField(Static):
    """Floating particles in the background."""

    _frame: reactive[int] = reactive(0)

    def __init__(self, num_particles: int = 30, **kwargs) -> None:
        super().__init__(**kwargs)
        self._num_particles = num_particles
        # Each particle: [x, y, vx, vy, size]
        self._particles: List[List[float]] = []
        for _ in range(num_particles):
            self._particles.append(
                [
                    hash(str(_)) % 40,  # x
                    hash(str(_ + 100)) % 10,  # y
                    (hash(str(_ + 200)) % 100) / 100 * 0.5 - 0.25,  # vx
                    (hash(str(_ + 300)) % 100) / 100 * 0.3 - 0.15,  # vy
                    (hash(str(_ + 400)) % 3) + 1,  # size
                ]
            )

    def on_mount(self) -> None:
        """Start animation."""
        self._timer = self.set_interval(0.05, self._tick)

    def _tick(self) -> None:
        """Update particles."""
        self._frame += 1
        for p in self._particles:
            p[0] += p[2]
            p[1] += p[3]

            # Wrap around
            if p[0] < 0:
                p[0] = 40
            if p[0] > 40:
                p[0] = 0
            if p[1] < 0:
                p[1] = 10
            if p[1] > 10:
                p[1] = 0

    def render(self) -> RenderResult:
        """Render particles."""
        width = 50
        height = 5

        grid: List[List[str]] = [[" " for _ in range(width)] for _ in range(height)]

        for p in self._particles:
            x, y = int(p[0]), int(p[1])
            if 0 <= x < width and 0 <= y < height:
                # Particle character based on size
                chars = ["·", "•", "●", "◆"]
                char = chars[min(int(p[4]), len(chars) - 1)]
                grid[y][x] = char

        lines: List[Text] = []
        for row in grid:
            line = Text()
            for char in row:
                if char != " ":
                    # Varying opacity
                    colors = ["#21262d", "#30363d", "#484f58", "#8b949e"]
                    color = colors[hash(char) % len(colors)]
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


class PulsingText(Static):
    """Text that pulses with a glow effect."""

    _frame: reactive[int] = reactive(0)
    _visible: reactive[bool] = reactive(False)

    def __init__(self, text: str = "Document Intelligence Pipeline", **kwargs) -> None:
        super().__init__(**kwargs)
        self._text = text

    def on_mount(self) -> None:
        """Start animation after delay."""
        self.set_timer(1.0, self._show)
        self._timer = self.set_interval(0.08, self._tick)

    def _show(self) -> None:
        """Make text visible."""
        self._visible = True

    def _tick(self) -> None:
        """Pulse animation."""
        self._frame += 1

    def render(self) -> RenderResult:
        """Render pulsing text."""
        if not self._visible:
            return Text("")

        # Calculate pulse intensity
        pulse = (math.sin(self._frame * 0.15) + 1) / 2

        # Interpolate color
        colors = ["#484f58", "#8b949e", "#a5d6ff"]
        color_idx = int(pulse * 2)
        color = colors[min(color_idx, len(colors) - 1)]

        text = Text()

        # Add decorative elements
        text.append("◇ ", style=Style(color="#3fb950"))
        text.append(self._text, style=Style(color=color))
        text.append(" ◇", style=Style(color="#3fb950"))

        return Align.center(text)


class LoadingDots(Static):
    """Animated loading dots with orbit effect."""

    _frame: reactive[int] = reactive(0)

    def on_mount(self) -> None:
        """Start animation."""
        self._timer = self.set_interval(0.05, self._tick)

    def _tick(self) -> None:
        """Advance animation."""
        self._frame = (self._frame + 1) % 60

    def render(self) -> RenderResult:
        """Render orbiting dots."""
        text = Text()

        # Center dot
        text.append("●", style=Style(color="#58a6ff"))

        # Orbiting dots
        for i in range(3):
            angle = (self._frame * 6 + i * 120) * math.pi / 180
            # Calculate position (simplified for text)
            phase = int((angle / (2 * math.pi)) * 8) % 8

            # Create orbit trail
            orbit_chars = ["○", "◌", "○", "◌", "○", "◌", "○", "◌"]
            text.append(" ")
            text.append(orbit_chars[phase], style=Style(color="#3fb950"))

        text.append("  ")
        text.append("Loading", style=Style(color="#8b949e"))

        # Animated dots
        num_dots = (self._frame // 10) % 4
        text.append("." * num_dots, style=Style(color="#8b949e"))

        return Align.center(text)


class GeometricSplashScreen(Screen):
    """Geometric particle-style splash screen."""

    CSS = """
    GeometricSplashScreen {
        align: center middle;
        background: #0d1117;
    }
    
    #geo-container {
        align: center middle;
        width: auto;
        height: auto;
    }
    
    #particles {
        text-align: center;
        height: 5;
    }
    
    #rings {
        text-align: center;
        height: 12;
    }
    
    #logo {
        text-align: center;
        margin-top: 1;
        height: 7;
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
        margin-top: 2;
        color: #484f58;
    }
    """

    def __init__(self, dismiss_callback: callable = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._dismiss_callback = dismiss_callback
        self._dismissed = False

    def compose(self) -> ComposeResult:
        """Compose the splash screen layout."""
        with Middle(id="geo-container"):
            with Center():
                yield ParticleField(id="particles")
                yield ExpandingRings(id="rings")
                yield AssemblingLogo(id="logo")
                yield PulsingText(id="subtitle")
                yield LoadingDots(id="loading")
                yield Static("◆ v1.0.0 ◆", id="version")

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
