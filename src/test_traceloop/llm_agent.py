from __future__ import annotations

import json
import os
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from openai import OpenAI

from traceloop.sdk.decorators import agent

from .tools import add, subtract, multiply, divide


TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "subtract",
            "description": "Subtract b from a (a - b).",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "divide",
            "description": "Divide a by b (a / b).",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
]


TOOL_MAP = {
    "add": add,
    "subtract": subtract,
    "multiply": multiply,
    "divide": divide,
}


def ensure_env(dotenv_path: Optional[str] = None) -> None:
    """Load environment variables for OpenAI from a .env file.

    If `dotenv_path` is provided, it will be used. Otherwise, respects defaults.
    """
    if dotenv_path:
        load_dotenv(dotenv_path=dotenv_path, override=False)
    else:
        load_dotenv(override=False)


def get_openai_client() -> OpenAI:
    # Uses env var OPENAI_API_KEY and optional OPENAI_BASE_URL if set
    return OpenAI()


SYSTEM_PROMPT = (
    "You are a helpful assistant for simple math. "
    "Decide if the user request is a basic math calculation. "
    "If yes, use the provided tools (add, subtract, multiply, divide) to compute the answer. "
    "If not math, politely explain you only handle simple arithmetic."
)


@agent(name="math-agent-llm", version=1)
def llm_turn(
    client: OpenAI,
    messages: List[Dict[str, Any]],
    model: str = "gpt-4o-mini",
    max_tool_iters: int = 4,
) -> Dict[str, Any]:
    """Execute a single turn: send messages to the model, handle tool calls until final answer."""
    # First request
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS_SPEC,
        tool_choice="auto",
        temperature=0,
    )
    choice = resp.choices[0]

    # Iteratively resolve tool calls
    iters = 0
    while True:
        msg = choice.message
        tool_calls = msg.tool_calls or []
        if not tool_calls:
            # Final assistant message
            messages.append({"role": "assistant", "content": msg.content or ""})
            return {"messages": messages, "assistant": msg.content or ""}

        # Append assistant message with tool_calls so the model sees its own intent
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [tc.model_dump() for tc in tool_calls],
            }
        )

        # Execute tools and append tool outputs as messages
        for tc in tool_calls:
            fn = tc.function
            name = fn.name
            args = json.loads(fn.arguments or "{}")
            try:
                result = TOOL_MAP[name](**args)
                content = json.dumps({"result": result})
            except ZeroDivisionError:
                content = json.dumps({"error": "division_by_zero"})
            except Exception as e:
                content = json.dumps({"error": str(e)})

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": content,
                }
            )

        # Ask the model again with the new tool outputs
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SPEC,
            tool_choice="auto",
            temperature=0,
        )
        choice = resp.choices[0]

        iters += 1
        if iters >= max_tool_iters:
            # Avoid infinite loops
            messages.append(
                {
                    "role": "assistant",
                    "content": "I'm unable to complete the operation right now.",
                }
            )
            return {"messages": messages, "assistant": "I'm unable to complete the operation right now."}

