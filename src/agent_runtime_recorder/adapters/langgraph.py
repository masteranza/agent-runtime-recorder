from __future__ import annotations

from collections.abc import AsyncIterable, Iterable
from typing import Any, Dict, Tuple

from ..recorder import RunRecorder


def _normalize_chunk(chunk: Any) -> Tuple[str, Dict[str, Any]]:
    if isinstance(chunk, tuple) and len(chunk) == 2 and isinstance(chunk[0], str):
        mode, payload = chunk
        return mode, {"payload": payload}
    if isinstance(chunk, dict):
        event = str(chunk.get("event") or chunk.get("type") or "event")
        return event, dict(chunk)
    return "event", {"payload": repr(chunk)}


def record_stream(stream: Iterable[Any], run: RunRecorder) -> Iterable[Any]:
    for chunk in stream:
        mode, attrs = _normalize_chunk(chunk)
        run.event(f"framework.langgraph.{mode}", attrs)
        yield chunk


async def record_astream(stream: AsyncIterable[Any], run: RunRecorder) -> AsyncIterable[Any]:
    async for chunk in stream:
        mode, attrs = _normalize_chunk(chunk)
        run.event(f"framework.langgraph.{mode}", attrs)
        yield chunk
