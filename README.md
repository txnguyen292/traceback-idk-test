Simple Math Agent traced with traceloop-sdk
==========================================

This repo contains a tiny chat agent that recognizes basic math requests and executes them via annotated tools (@tool), with the agent logic annotated via @agent. Traces are exported to the console locally using OpenTelemetry’s ConsoleSpanExporter through traceloop’s SDK.

Run locally
-----------

- Using the module:

  - `PYTHONPATH=src python -m test_traceloop`

- Or via the console script (after install/editable install):

  - `uv run math-agent` (if using uv) or after `pip install -e .`, run `math-agent`

Typer CLI
---------

- After install: `pip install -e .`
- Examples:
  - Interactive chat: `math-typer chat`
  - One-off message: `math-typer message "3 + 4"`
  - Direct math tool: `math-typer math --op multiply 7 8`
  - With custom app name and session id: `math-typer --app-name my-app --session-id 123 chat`
  - Save spans to file locally: `math-typer --trace-file traces.json chat`
  - LLM chat with tools (OpenAI): `math-typer chat-llm --dotenv /Users/tungnguyen/personal_projects/.env`

Save Traces to a File
---------------------

- Use the Typer option: `--trace-file path` to write each span as a JSON object (pretty-printed) to `path`.
- Programmatically: call `init_tracing_local(app_name, trace_file="traces.jsonl")`.
- If `TRACELOOP_API_KEY` is set, the SDK exports to Traceloop Cloud instead of the file exporter.

OpenAI LLM Agent
-----------------

- Loads environment variables from a `.env` file (default: `/Users/tungnguyen/personal_projects/.env`) using `python-dotenv`.
- Requires `OPENAI_API_KEY` in the `.env` file (and optional `OPENAI_BASE_URL`).
- Runs tool-calling with the `@tool` functions to compute results, so traces show model calls and tool spans.

What to try
-----------

- `3 + 4`
- `(3 + 4) * 2`  (multi-step, uses multiple tool calls)
- `subtract 5 from 12`
- `multiply 7 by 8`
- `divide 9 by 3`

Tracing
-------

- The app initializes traceloop with a console exporter for local development, so no API key is required. Spans for the agent, parsing task, and tools print to your terminal.
- For full profiling UI, export to Traceloop Cloud by setting `TRACELOOP_API_KEY` in your environment and run the app; then open your Traceloop dashboard to see traces grouped by workflow/agent, with spans for `parse_intent`, `evaluate_expression`, and each math `@tool` call.
