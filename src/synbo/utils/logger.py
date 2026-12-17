from rich.console import Console
from rich.theme import Theme


class RXNConsole:
    """Provide the shared Rich console."""

    def __init__(
        self,
        *,
        muted: bool = False,
        force_terminal: bool = True,
    ):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True

        self.theme = Theme(
            {
                "info": "cyan",
                "warning": "yellow",
                "error": "bold red",
                "success": "green",
                "path": "magenta",
            }
        )
        self.console = Console(theme=self.theme, force_terminal=force_terminal, quiet=muted, color_system="auto")

    def get_console(self) -> Console:
        return self.console

    def _set_muted(self, muted: bool) -> None:
        self.console.quiet = muted


_logger_default = RXNConsole()
console: Console = _logger_default.get_console()
