from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

EventType = Literal["message", "progress_start", "progress_update", "progress_end", "summary"]
EventLevel = Literal["debug", "info", "success", "warning", "error"]


@dataclass(frozen=True)
class ProgressEvent:
    """Structured progress event for non-terminal renderers."""

    type: EventType
    stage: str
    message: str = ""
    level: EventLevel = "info"
    current: int | float | None = None
    total: int | float | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "type": self.type,
            "stage": self.stage,
            "message": self.message,
            "level": self.level,
        }
        if self.current is not None:
            data["current"] = self.current
        if self.total is not None:
            data["total"] = self.total
        if self.payload:
            data["payload"] = dict(self.payload)
        return data


class ProgressReporter(Protocol):
    def emit(self, event: ProgressEvent) -> None:
        """Receive one structured progress event."""


class NullReporter:
    def emit(self, event: ProgressEvent) -> None:
        return None


class RichReporter:
    """Simple terminal renderer for progress events."""

    def __init__(self, console: Any | None = None) -> None:
        if console is None:
            from rich.console import Console

            console = Console()
        self.console = console

    def emit(self, event: ProgressEvent) -> None:
        style_by_level = {
            "debug": "dim",
            "info": "cyan",
            "success": "green",
            "warning": "yellow",
            "error": "bold red",
        }
        message = event.message or event.stage
        if event.current is not None and event.total is not None:
            message = f"{message} ({event.current}/{event.total})"
        self.console.print(f"[{event.stage}] {message}", style=style_by_level.get(event.level))


class CallbackReporter:
    """Adapter for callbacks that consume JSON-serializable event dictionaries."""

    def __init__(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self.callback = callback

    def emit(self, event: ProgressEvent) -> None:
        self.callback(event.to_dict())


class ListReporter:
    """Record emitted event dictionaries."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def emit(self, event: ProgressEvent) -> None:
        self.events.append(event.to_dict())


ReporterLike = ProgressReporter | Callable[[dict[str, Any]], None] | None


def coerce_reporter(reporter: ReporterLike = None) -> ProgressReporter:
    if reporter is None:
        return NullReporter()
    if hasattr(reporter, "emit"):
        return reporter
    if callable(reporter):
        return CallbackReporter(reporter)
    raise TypeError("reporter must be None, a callable, or an object with an emit(event) method")


def emit_event(
    reporter: ProgressReporter,
    event_type: EventType,
    stage: str,
    message: str = "",
    *,
    level: EventLevel = "info",
    current: int | float | None = None,
    total: int | float | None = None,
    payload: dict[str, Any] | None = None,
) -> None:
    reporter.emit(
        ProgressEvent(
            type=event_type,
            stage=stage,
            message=message,
            level=level,
            current=current,
            total=total,
            payload={} if payload is None else payload,
        )
    )
