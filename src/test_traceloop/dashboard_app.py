from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM Performance Dashboard (traceloop spans)")
    parser.add_argument(
        "--file",
        "-f",
        default="traces.json",
        help="Path to spans file exported by ConsoleSpanExporter (pretty JSON per span)",
    )
    return parser.parse_args()


def _parse_iso8601(ts: str) -> datetime:
    # Convert e.g. 2025-09-16T16:12:01.317404Z to aware datetime
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _iter_json_documents(blob: str):
    # Robustly parse multiple JSON objects concatenated together
    decoder = json.JSONDecoder()
    idx = 0
    length = len(blob)
    ws = re.compile(r"\s*", re.S)
    while idx < length:
        m = ws.match(blob, idx)
        idx = m.end()
        if idx >= length:
            break
        obj, end = decoder.raw_decode(blob, idx)
        yield obj
        idx = end


@st.cache_data(show_spinner=False)
def load_spans(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = f.read()
    spans = list(_iter_json_documents(data))
    return spans


def build_dataframe(spans: List[Dict[str, Any]]) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    for s in spans:
        attrs = s.get("attributes", {}) or {}
        res = (s.get("resource", {}) or {}).get("attributes", {}) or {}

        start = _parse_iso8601(s.get("start_time"))
        end = _parse_iso8601(s.get("end_time"))
        dur_ms = (end - start).total_seconds() * 1000.0

        # Span kind (Traceloop logical kind)
        span_kind = attrs.get("traceloop.span.kind")

        # Identify LLM spans and token usage (support both llm.* and gen_ai.*)
        model = (
            attrs.get("llm.request.model")
            or attrs.get("gen_ai.request.model")
            or attrs.get("gen_ai.model")
        )
        system = attrs.get("llm.system") or attrs.get("gen_ai.system")
        is_llm = bool(model) or any(
            k in attrs for k in ("llm.request.type", "gen_ai.request.type")
        )
        prompt_tokens = (
            attrs.get("llm.usage.prompt_tokens")
            or attrs.get("gen_ai.usage.input_tokens")
        )
        completion_tokens = (
            attrs.get("llm.usage.completion_tokens")
            or attrs.get("gen_ai.usage.output_tokens")
        )
        total_tokens = (
            attrs.get("llm.usage.total_tokens")
            or attrs.get("gen_ai.usage.total_tokens")
        )

        records.append(
            {
                "name": s.get("name"),
                "status": (s.get("status", {}) or {}).get("status_code"),
                "service": res.get("service.name"),
                "workflow": attrs.get("traceloop.workflow.name"),
                "entity_name": attrs.get("traceloop.entity.name"),
                "entity_path": attrs.get("traceloop.entity.path"),
                "span_kind": span_kind,
                "start_time": start,
                "end_time": end,
                "duration_ms": dur_ms,
                "is_llm": is_llm,
                "model": model,
                "system": system,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }
        )
    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df["minute"] = df["start_time"].dt.floor("min")
    return df


def overview_tab(df: pd.DataFrame):
    st.subheader("Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total spans", len(df))
    c2.metric("Agent runs", int((df["span_kind"] == "agent").sum()))
    c3.metric("Tool calls", int((df["span_kind"] == "tool").sum()))
    c4.metric("LLM calls", int(df["is_llm"].sum()))

    if not df.empty:
        st.markdown("### Throughput over time (spans/min)")
        ts = df.groupby("minute").size().rename("count").reset_index()
        st.line_chart(ts, x="minute", y="count")

        st.markdown("### Avg duration by span kind (ms)")
        avg_dur = (
            df.groupby("span_kind")["duration_ms"].mean().sort_values(ascending=False)
        )
        st.bar_chart(avg_dur)


def llm_tab(df: pd.DataFrame):
    st.subheader("LLM Metrics")
    llm = df[df["is_llm"]]
    if llm.empty:
        st.info("No LLM spans found.")
        return

    models = sorted([m for m in llm["model"].dropna().unique()])
    model_filter = st.multiselect("Model filter", models, default=models)
    llm = llm[llm["model"].isin(model_filter)] if model_filter else llm

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LLM calls", len(llm))
    c2.metric("Avg latency (ms)", f"{llm['duration_ms'].mean():.1f}")
    c3.metric(
        "Total prompt tokens",
        int(llm["prompt_tokens"].fillna(0).sum()),
    )
    c4.metric(
        "Total completion tokens",
        int(llm["completion_tokens"].fillna(0).sum()),
    )

    st.markdown("### Latency by model")
    lat_by_model = llm.groupby("model")["duration_ms"].mean().sort_values()
    st.bar_chart(lat_by_model)

    st.markdown("### Tokens by model")
    toks = (
        llm.groupby("model")[
            ["prompt_tokens", "completion_tokens", "total_tokens"]
        ]
        .sum()
        .fillna(0)
        .astype(int)
    )
    st.dataframe(toks)


def agents_tools_tab(df: pd.DataFrame):
    st.subheader("Agents & Tools")
    agents = df[df["span_kind"] == "agent"]
    tools = df[df["span_kind"] == "tool"]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Agent durations (top 10)")
        top_agents = (
            agents.groupby("entity_name")["duration_ms"].mean().sort_values(ascending=False).head(10)
        )
        st.bar_chart(top_agents)
    with c2:
        st.markdown("### Tool durations (avg ms, top 10)")
        top_tools = (
            tools.groupby("entity_name")["duration_ms"].mean().sort_values(ascending=False).head(10)
        )
        st.bar_chart(top_tools)

    st.markdown("### Recent spans")
    st.dataframe(
        df.sort_values("start_time", ascending=False)[
            [
                "start_time",
                "name",
                "span_kind",
                "workflow",
                "entity_name",
                "model",
                "duration_ms",
                "status",
            ]
        ].head(100)
    )


def main():
    args = parse_args()
    st.set_page_config(page_title="LLM Performance Dashboard", layout="wide")

    st.sidebar.title("Data Source")
    file_path = st.sidebar.text_input("Traces file", value=args.file)

    try:
        spans = load_spans(file_path)
    except FileNotFoundError:
        st.error(f"File not found: {file_path}")
        return
    except Exception as e:
        st.error(f"Failed to load spans: {e}")
        return

    df = build_dataframe(spans)

    st.title("LLM Performance Dashboard")
    if df.empty:
        st.info("No spans parsed. Ensure the file is a ConsoleSpanExporter dump.")
        return

    # Sidebar filters
    services = sorted(df["service"].dropna().unique())
    service_sel = st.sidebar.multiselect("Service filter", services, default=services)
    if service_sel:
        df = df[df["service"].isin(service_sel)]

    workflows = sorted(df["workflow"].dropna().unique())
    wf_sel = st.sidebar.multiselect("Workflow filter", workflows, default=workflows)
    if wf_sel:
        df = df[df["workflow"].isin(wf_sel)]

    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "LLM", "Agents & Tools", "Raw Data"])
    with tab1:
        overview_tab(df)
    with tab2:
        llm_tab(df)
    with tab3:
        agents_tools_tab(df)
    with tab4:
        st.dataframe(df)


if __name__ == "__main__":
    main()

