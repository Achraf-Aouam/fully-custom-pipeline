"""
WebSocket connection manager for broadcasting real-time events to clients.

Maintains a set of active WebSocket connections and provides a broadcast
method that sends JSON messages to all connected clients.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Set

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manages active WebSocket connections and broadcasts messages."""

    def __init__(self) -> None:
        self._connections: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.add(ws)
        logger.info("WebSocket client connected (%d total)", len(self._connections))

    def disconnect(self, ws: WebSocket) -> None:
        self._connections.discard(ws)
        logger.info("WebSocket client disconnected (%d total)", len(self._connections))

    async def broadcast(self, message: Dict[str, Any]) -> None:
        """Send a JSON message to all connected clients.

        Broken connections are silently removed.
        """
        if not self._connections:
            return

        payload = json.dumps(message)
        broken: list[WebSocket] = []

        for ws in self._connections:
            try:
                await ws.send_text(payload)
            except Exception:
                broken.append(ws)

        for ws in broken:
            self._connections.discard(ws)

    @property
    def active_connections(self) -> int:
        return len(self._connections)


# Module-level singleton shared by the FastAPI app
manager = ConnectionManager()
