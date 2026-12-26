"""AI summary of the filtered shipping data, using Groq's free API.

Only totals and averages are sent. No customer or order IDs.
"""
import json
import os
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"

PROMPT = """You brief a candy company manager who is not technical.
Use ONLY the numbers in the data. Do not calculate new numbers or guess causes.
Delivery days are estimates, so say "estimated". Plain English, under 150 words.
Format: one headline sentence, 3 short bullet points, one suggested next step.
If a group has fewer than 30 orders, do not draw conclusions from it.
"Late" means over the chosen day limit; it is not an official company target.
Factory, region and state gaps of a few points are normal variation: do not call them problems
or suggest action on them. Ship mode is the main thing the company can change."""


def get_api_key() -> str | None:
    """Read GROQ_API_KEY from the environment, or from the project's .env file."""
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    env = Path(__file__).resolve().parents[1] / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GROQ_API_KEY":
                return value.strip().strip("\"'") or None
    return None


def build_facts(df: pd.DataFrame, limit: int) -> dict:
    """Totals and averages for the current selection. All maths happens here."""
    def group(column: str) -> list[dict]:
        t = df.assign(late=df["lead_time_adj_days"] > limit).groupby(column).agg(
            orders=("order_id", "nunique"), avg_days=("lead_time_adj_days", "mean"),
            late_percent=("late", "mean"))
        t["late_percent"] *= 100
        return t.round(1).reset_index().to_dict("records")

    states = [s for s in group("state") if s["orders"] >= 30]
    return {
        "late_means_more_than_days": limit,
        "orders": int(df["order_id"].nunique()),
        "avg_days": round(float(df["lead_time_adj_days"].mean()), 1),
        "late_percent": round(float((df["lead_time_adj_days"] > limit).mean() * 100), 1),
        "by_ship_mode": group("ship_mode"),
        "by_region": group("region"),
        "by_factory": group("factory"),
        "states_with_most_late": sorted(states, key=lambda s: -s["late_percent"])[:5],
    }


def ai_summary(facts: dict, api_key: str) -> str:
    response = requests.post(
        URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": MODEL,
            "temperature": 0.2,
            "reasoning_effort": "low",
            "max_completion_tokens": 1000,
            "messages": [
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": json.dumps(facts)},
            ],
        },
        timeout=30,
    )
    if response.status_code == 429:
        raise RuntimeError("Free AI limit reached. Wait a minute and try again.")
    if response.status_code == 401:
        raise RuntimeError("The Groq API key is not valid.")
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def summary_panel(df: pd.DataFrame, limit: int) -> None:
    """Button and result box for the Streamlit dashboard."""
    import streamlit as st

    facts = build_facts(df, limit)
    current = json.dumps(facts, sort_keys=True)
    if st.button("✨ Generate AI summary", type="primary"):
        key = get_api_key()
        if not key:
            try:
                key = st.secrets["GROQ_API_KEY"]  # used on Streamlit Cloud
            except (KeyError, FileNotFoundError):
                st.error("No Groq API key found.")
                return
        try:
            with st.spinner("Writing summary..."):
                st.session_state["ai_text"] = (current, ai_summary(facts, key))
        except (RuntimeError, requests.RequestException) as error:
            st.error(f"Could not create the summary. {error}")
    saved = st.session_state.get("ai_text")
    if saved and saved[0] == current:  # hide it once the filters change
        with st.container(border=True):
            st.markdown(saved[1].replace("$", "\\$"))
            st.caption("Written by AI from the figures for your current filters. Check before sharing.")


if __name__ == "__main__":  # quick test: python src/ai_summary.py
    from routes import add_adjusted_lead_time, add_factory, load_clean

    path = Path(__file__).resolve().parents[1] / "data/clean/orders_clean.csv"
    data, _ = add_adjusted_lead_time(add_factory(load_clean(path)))
    key = get_api_key()
    if not key:
        raise SystemExit("GROQ_API_KEY not found in the environment or in .env")
    print(ai_summary(build_facts(data[~data["is_canada"]], 5), key))