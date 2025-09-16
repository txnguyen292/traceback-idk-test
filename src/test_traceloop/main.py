from __future__ import annotations

import os
import sys
from typing import Optional

from rich.console import Console
from rich.prompt import Prompt
from rich.panel import Panel
from rich.text import Text

from .agent import handle_message, init_tracing_local


def run_chat(session_id: Optional[str] = None) -> None:
    console = Console()

    console.print(Panel.fit("Simple Math Agent (traced with traceloop)", style="bold cyan"))
    console.print("Type 'exit' to quit. Examples: '3 + 4', 'subtract 5 from 12', 'multiply 7 by 8'.\n")

    while True:
        try:
            user_input = Prompt.ask("You")
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye!", style="bold green")
            break

        if user_input.strip().lower() in {"exit", "quit"}:
            console.print("Goodbye!", style="bold green")
            break

        reply = handle_message(user_input)
        console.print(Text.from_markup(f"[bold yellow]Agent:[/bold yellow] {reply}"))


def main(argv: Optional[list[str]] = None) -> int:
    argv = argv or sys.argv[1:]

    # Prefer local console tracing to avoid needing an API key
    init_tracing_local(app_name="math-agent-local")

    run_chat()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

