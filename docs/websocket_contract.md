# WebSocket Contract

> **Document status:** `live spec`
> **Last verified against code:** `2026-04-03`
> **Implementation sources:** [`pipeline/api/main.py`](../pipeline/api/main.py), [`pipeline/core/result_receiver.py`](../pipeline/core/result_receiver.py)

The pipeline API server exposes a WebSocket endpoint at `WS /ws`.

- Clients connect and receive pushed JSON messages.
- The server accepts the connection immediately.
- The server waits on `receive_text()` to detect disconnects, so clients should periodically send a text frame or otherwise keep the connection active.

## Message Types

### `job_created`

Sent when a new job is submitted through `POST /jobs`.

```json
{
  "event": "job_created",
  "job_id": "abc-123",
  "file_name": "invoice.pdf",
  "input_path": "D:/input/invoice.pdf",
  "status": "PENDING",
  "queue_position": 5
}
```

Notes:

- `file_name` may be `null`
- `queue_position` may be `null`

### `job_status_changed`

Sent whenever a job transitions to a new status.

```json
{
  "event": "job_status_changed",
  "job_id": "abc-123",
  "status": "COMPLETED",
  "duration_seconds": 8.3
}
```

Statuses include:

- `PROCESSING`
- `KIE_RUNNING`
- `COMPLETED`
- `COMPLETED_PARTIAL`
- `FAILED`
- `INTERRUPTED`
- `TIMED_OUT`

`duration_seconds` may be `null` for non-terminal states.

### `queue_stats_updated`

Sent after every `job_created` and `job_status_changed` broadcast.

```json
{
  "event": "queue_stats_updated",
  "pending_count": 4,
  "processing_count": 2,
  "completed_count": 15
}
```

These are intentionally lightweight aggregate counts, not the full `/queue/stats` response.

## Client Usage

### JavaScript / React

```js
const ws = new WebSocket("ws://localhost:8000/ws");

ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  switch (msg.event) {
    case "job_created":
      break;
    case "job_status_changed":
      break;
    case "queue_stats_updated":
      break;
  }
};
```

### Python

```python
import json
import websockets.asyncio.client

async with websockets.asyncio.client.connect("ws://localhost:8000/ws") as ws:
    async for raw in ws:
        msg = json.loads(raw)
        print(msg["event"], msg)
```
