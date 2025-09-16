from __future__ import annotations

from typing import Optional
from enum import Enum

import typer

from .agent import init_tracing_local, handle_message
from .main import run_chat
from .tools import add, subtract, multiply, divide
from .llm_agent import ensure_env, get_openai_client, llm_turn, SYSTEM_PROMPT


app = typer.Typer(no_args_is_help=True, help="Simple Math Agent CLI (Typer)")


class Op(str, Enum):
    add = "add"
    subtract = "subtract"
    multiply = "multiply"
    divide = "divide"


@app.callback()
def _init(
    app_name: str = typer.Option(
        "math-agent-cli", "--app-name", help="Tracing service name"
    ),
    session_id: Optional[str] = typer.Option(
        None, "--session-id", help="Optional association session id"
    ),
    trace_file: Optional[str] = typer.Option(
        None,
        "--trace-file",
        help="If set, save spans as JSON lines to this file (local exporter)",
        show_default=False,
    ),
):
    """Initialize tracing for all subcommands.

    If TRACELOOP_API_KEY is set, exports to Traceloop Cloud; otherwise logs spans to console.
    """
    init_tracing_local(app_name=app_name, session_id=session_id, trace_file=trace_file)


@app.command(help="Start an interactive chat session")
def chat() -> None:
    run_chat()


@app.command(help="Send a single message and print the agent's reply")
def message(
    text: str = typer.Argument(..., help="User message, e.g. '3 + 4'"),
) -> None:
    reply = handle_message(text)
    typer.echo(reply)


@app.command(help="Perform a math operation directly using tools")
def math(
    op: Op = typer.Option(..., "-o", "--op", help="Operation to perform"),
    a: float = typer.Argument(..., help="First operand"),
    b: float = typer.Argument(..., help="Second operand"),
) -> None:
    try:
        if op == Op.add:
            res = add(a, b)
        elif op == Op.subtract:
            res = subtract(a, b)
        elif op == Op.multiply:
            res = multiply(a, b)
        else:  # divide
            res = divide(a, b)
        typer.echo(f"Result: {res}")
    except ZeroDivisionError:
        typer.secho("Division by zero is not allowed.", fg=typer.colors.RED)
        raise typer.Exit(code=1)


@app.command(name="chat-llm", help="Interactive chat using OpenAI with tool calling")
def chat_llm(
    model: str = typer.Option("gpt-4o-mini", "--model", help="OpenAI model"),
    dotenv: Optional[str] = typer.Option(
        "/Users/tungnguyen/personal_projects/.env",
        "--dotenv",
        help="Path to .env file with OPENAI_API_KEY",
        show_default=True,
    ),
    system_prompt: str = typer.Option(
        SYSTEM_PROMPT, "--system", help="System prompt seed"
    ),
) -> None:
    ensure_env(dotenv)
    client = get_openai_client()

    from rich.console import Console
    from rich.prompt import Prompt
    from rich.panel import Panel
    from rich.text import Text

    console = Console()
    console.print(Panel.fit("Math Agent (OpenAI + Tools)", style="bold cyan"))
    console.print("Type 'exit' to quit. Examples: '(3 + 4) * 2', 'add 10 and 5'.\n")

    messages = [{"role": "system", "content": system_prompt}]

    while True:
        try:
            user_input = Prompt.ask("You")
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye!", style="bold green")
            break

        if user_input.strip().lower() in {"exit", "quit"}:
            console.print("Goodbye!", style="bold green")
            break

        messages.append({"role": "user", "content": user_input})
        result = llm_turn(client=client, messages=messages, model=model)
        messages = result["messages"]
        console.print(Text.from_markup(f"[bold yellow]Agent:[/bold yellow] {result['assistant'] or ''}"))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
