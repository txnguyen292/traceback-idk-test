from __future__ import annotations

from traceloop.sdk.decorators import tool


@tool(name="add", version=1)
def add(a: float, b: float) -> float:
    return a + b


@tool(name="subtract", version=1)
def subtract(a: float, b: float) -> float:
    return a - b


@tool(name="multiply", version=1)
def multiply(a: float, b: float) -> float:
    return a * b


@tool(name="divide", version=1)
def divide(a: float, b: float) -> float:
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero")
    return a / b

