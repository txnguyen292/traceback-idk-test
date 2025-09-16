from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass
import ast
from typing import Optional, Tuple

from traceloop.sdk import Traceloop
from traceloop.sdk.decorators import agent, task

from .tools import add, subtract, multiply, divide


@dataclass
class ParsedOperation:
    op: str
    a: float
    b: float


@task(name="parse_intent", version=1)
def parse_intent(message: str) -> Optional[ParsedOperation]:
    text = message.strip().lower()

    # 1) Symbol pattern like "3 + 4", "10-2", "6*7", "8/2"
    sym_match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*([+\-*/x])\s*(-?\d+(?:\.\d+)?)\s*", text)
    if sym_match:
        a, sym, b = sym_match.groups()
        sym = 'x' if sym == 'x' else sym
        op = {
            '+': 'add',
            '-': 'subtract',
            '*': 'multiply',
            'x': 'multiply',
            '/': 'divide',
        }.get(sym)
        if op:
            return ParsedOperation(op=op, a=float(a), b=float(b))

    # 2) Keyword patterns
    patterns: Tuple[Tuple[str, re.Pattern[str]], ...] = (
        ("add", re.compile(r"^\s*add\s+(-?\d+(?:\.\d+)?)\s+(?:and|\+|with)\s+(-?\d+(?:\.\d+)?)\s*$")),
        ("subtract", re.compile(r"^\s*subtract\s+(-?\d+(?:\.\d+)?)\s+(?:from)\s+(-?\d+(?:\.\d+)?)\s*$")),
        ("multiply", re.compile(r"^\s*multiply\s+(-?\d+(?:\.\d+)?)\s+(?:by|x|\*)\s+(-?\d+(?:\.\d+)?)\s*$")),
        ("divide", re.compile(r"^\s*divide\s+(-?\d+(?:\.\d+)?)\s+(?:by|/)\s+(-?\d+(?:\.\d+)?)\s*$")),
        ("add", re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(?:plus|\+)\s+(-?\d+(?:\.\d+)?)\s*$")),
        ("subtract", re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(?:minus|\-)\s+(-?\d+(?:\.\d+)?)\s*$")),
        ("multiply", re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(?:times|x|\*)\s+(-?\d+(?:\.\d+)?)\s*$")),
        ("divide", re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(?:divided by|/)\s+(-?\d+(?:\.\d+)?)\s*$")),
    )

    for op_name, pat in patterns:
        m = pat.search(text)
        if m:
            g1, g2 = m.groups()
            # For "subtract X from Y" we captured X then Y, but operation is Y - X
            if op_name == "subtract" and "from" in pat.pattern:
                return ParsedOperation(op=op_name, a=float(g2), b=float(g1))
            return ParsedOperation(op=op_name, a=float(g1), b=float(g2))

    return None


def _sanitize_expression(expr: str) -> str:
    # Normalize common variants and keep only allowed characters
    expr = expr.strip().lower().replace("x", "*")
    return expr


def _is_expression(text: str) -> bool:
    text = _sanitize_expression(text)
    return bool(re.search(r"[0-9]" , text) and re.search(r"[+\-*/()\.]", text))


def _validate_ast(node: ast.AST) -> None:
    allowed = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.USub,
        ast.UAdd,
        ast.Constant,
        ast.Load,
        ast.Pow,  # optional: allow power if desired; we won't map it
    )
    for n in ast.walk(node):
        if not isinstance(n, allowed):
            raise ValueError(f"Unsupported syntax: {type(n).__name__}")
        if isinstance(n, ast.Constant) and not isinstance(n.value, (int, float)):
            raise ValueError("Only numeric constants are allowed")


@task(name="evaluate_expression", version=1)
def evaluate_expression(expr: str) -> float:
    """Evaluate a math expression by breaking it into tool calls.

    Supported: numbers, +, -, *, /, parentheses, unary +/-.
    Each binary op is executed via the respective @tool function, so traces show the breakdown.
    """
    expr = _sanitize_expression(expr)

    tree = ast.parse(expr, mode="eval")
    _validate_ast(tree)

    def eval_node(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return eval_node(n.body)
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.UnaryOp):
            val = eval_node(n.operand)
            if isinstance(n.op, ast.USub):
                return -val
            if isinstance(n.op, ast.UAdd):
                return +val
            raise ValueError("Unsupported unary operator")
        if isinstance(n, ast.BinOp):
            left = eval_node(n.left)
            right = eval_node(n.right)
            if isinstance(n.op, ast.Add):
                return add(left, right)
            if isinstance(n.op, ast.Sub):
                return subtract(left, right)
            if isinstance(n.op, ast.Mult):
                return multiply(left, right)
            if isinstance(n.op, ast.Div):
                return divide(left, right)
            raise ValueError("Unsupported binary operator")
        raise ValueError("Unsupported expression structure")

    return eval_node(tree)


@agent(name="math-agent", version=1)
def handle_message(message: str) -> str:
    parsed = parse_intent(message)
    if not parsed:
        # Try full expression evaluation to support multi-step arithmetic
        if _is_expression(message):
            try:
                result = evaluate_expression(message)
                return f"Result: {result}"
            except ZeroDivisionError:
                return "Division by zero is not allowed."
            except Exception:
                return (
                    "I couldn't evaluate that expression. I support numbers, +, -, *, /, and parentheses."
                )
        else:
            return (
                "I can help with simple math like add, subtract, multiply, or divide. "
                "Try something like: '3 + 4', '(3 + 4) * 2', 'add 10 and 5', or 'divide 8 by 2'."
            )

    try:
        if parsed.op == "add":
            result = add(parsed.a, parsed.b)
        elif parsed.op == "subtract":
            result = subtract(parsed.a, parsed.b)
        elif parsed.op == "multiply":
            result = multiply(parsed.a, parsed.b)
        elif parsed.op == "divide":
            result = divide(parsed.a, parsed.b)
        else:
            return "Sorry, I only support add, subtract, multiply, and divide."
        return f"Result: {result}"
    except ZeroDivisionError:
        return "Division by zero is not allowed."
    except Exception:
        return "I ran into an error computing that. Please try again."


def init_tracing_local(
    app_name: str,
    session_id: Optional[str] = None,
    trace_file: Optional[str] = None,
) -> None:
    """Initialize Traceloop.

    - If `TRACELOOP_API_KEY` is set, export to Traceloop Cloud.
    - Otherwise, use a ConsoleSpanExporter for local dev.
    """
    from opentelemetry.sdk.trace.export import ConsoleSpanExporter

    if os.getenv("TRACELOOP_API_KEY"):
        Traceloop.init(
            app_name=app_name,
            disable_batch=True,
        )
    else:
        exporter = ConsoleSpanExporter()
        if trace_file:
            # Append JSON spans to a file using the console exporter
            # (one JSON object per span). File handle remains open for the
            # process lifetime; spans are flushed immediately due to disable_batch.
            os.makedirs(os.path.dirname(trace_file) or ".", exist_ok=True)
            exporter = ConsoleSpanExporter(out=open(trace_file, "a", buffering=1))

        Traceloop.init(
            app_name=app_name,
            exporter=exporter,              # Console or file
            disable_batch=True,             # Print immediately for dev
            telemetry_enabled=False,        # Keep local, reduce noise
        )

    # Attach session association so all spans can be grouped in traces
    Traceloop.set_association_properties({
        "session_id": session_id or str(uuid.uuid4()),
    })
