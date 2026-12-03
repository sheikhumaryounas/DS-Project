"""Notebook dashboard for the Home Credit Default Risk project.

Run from the repository root:

    streamlit run dashboard/app.py

The dashboard accepts any executed Jupyter notebook (.ipynb) - either uploaded
through the sidebar or picked from the repository's ``notebooks/`` folder - and
renders it section by section: markdown, (optional) code, text output, tables
and figures. When the project's leaderboard file exists it is shown on its own
tab with the key metrics.
"""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import nbformat
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
REPORTS_DIR = ROOT / "reports"

st.set_page_config(page_title="Home Credit Notebook Dashboard", layout="wide")


# --------------------------------------------------------------------------- helpers
def load_notebook(raw: bytes | str):
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return nbformat.reads(raw, as_version=4)


def split_sections(nb):
    """Group cells into sections that start at every markdown heading (#, ##, ###)."""
    sections, current = [], {"title": "Introduction", "level": 1, "cells": []}
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            m = re.match(r"^\s*(#{1,3})\s+(.+)", cell.source)
            if m:
                if current["cells"]:
                    sections.append(current)
                current = {"title": m.group(2).strip(), "level": len(m.group(1)), "cells": []}
        current["cells"].append(cell)
    if current["cells"]:
        sections.append(current)
    return sections


def notebook_stats(nb):
    code = [c for c in nb.cells if c.cell_type == "code"]
    outputs = [o for c in code for o in c.get("outputs", [])]
    return {
        "Cells": len(nb.cells),
        "Code cells": len(code),
        "Executed": sum(1 for c in code if c.get("execution_count")),
        "Figures": sum(1 for o in outputs if "image/png" in o.get("data", {})),
        "Tables": sum(1 for o in outputs if "text/html" in o.get("data", {})),
        "Errors": sum(1 for o in outputs if o.get("output_type") == "error"),
    }


def render_output(out, show_errors=True):
    otype = out.get("output_type")
    if otype == "stream":
        text = out.get("text", "")
        if text.strip():
            st.code(text, language=None)
    elif otype in ("execute_result", "display_data"):
        data = out.get("data", {})
        if "image/png" in data:
            st.image(io.BytesIO(base64.b64decode(data["image/png"])), use_container_width=True)
        elif "text/html" in data:
            html = data["text/html"]
            height = min(80 + 28 * html.count("<tr"), 650)
            components.html(f"<div style='font-family:sans-serif;font-size:13px;overflow:auto'>{html}</div>",
                            height=height, scrolling=True)
        elif "text/markdown" in data:
            st.markdown(data["text/markdown"])
        elif "text/plain" in data:
            st.code(data["text/plain"], language=None)
    elif otype == "error" and show_errors:
        st.error(f"{out.get('ename')}: {out.get('evalue')}")


def render_section(section, show_code, show_text_outputs):
    for cell in section["cells"]:
        if cell.cell_type == "markdown":
            st.markdown(cell.source, unsafe_allow_html=False)
        elif cell.cell_type == "code":
            if show_code:
                with st.expander(f"Code [{cell.get('execution_count') or ' '}]", expanded=False):
                    st.code(cell.source, language="python")
            for out in cell.get("outputs", []):
                if not show_text_outputs and out.get("output_type") == "stream":
                    continue
                render_output(out)


def gallery(nb):
    imgs = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            if "image/png" in o.get("data", {}):
                imgs.append(o["data"]["image/png"])
    if not imgs:
        st.info("This notebook has no figures.")
        return
    cols = st.columns(2)
    for i, b64 in enumerate(imgs):
        cols[i % 2].image(io.BytesIO(base64.b64decode(b64)), use_container_width=True)


# --------------------------------------------------------------------------- sidebar
st.sidebar.title("Notebook source")
uploaded = st.sidebar.file_uploader("Upload an executed notebook (.ipynb)", type=["ipynb"])
local = sorted(NB_DIR.glob("*.ipynb"))
choice = None
if not uploaded and local:
    choice = st.sidebar.selectbox("...or choose a project notebook", local, format_func=lambda p: p.name)

show_code = st.sidebar.toggle("Show code cells", value=False)
show_text = st.sidebar.toggle("Show printed text outputs", value=True)

if uploaded:
    nb_name, nb = uploaded.name, load_notebook(uploaded.getvalue())
elif choice:
    nb_name, nb = choice.name, load_notebook(choice.read_text(encoding="utf-8"))
else:
    st.title("Home Credit Default Risk - Notebook Dashboard")
    st.info("Upload an executed .ipynb notebook in the sidebar to display it.")
    st.stop()

sections = split_sections(nb)

# --------------------------------------------------------------------------- header
st.title(sections[0]["title"] if sections else nb_name)
st.caption(f"Notebook: `{nb_name}`")
stats = notebook_stats(nb)
for col, (k, v) in zip(st.columns(len(stats)), stats.items()):
    col.metric(k, v)
if stats["Executed"] == 0 and stats["Code cells"]:
    st.warning("This notebook has not been executed - run it first so outputs (tables, figures) can be displayed.")

leaderboard_path = REPORTS_DIR / "leaderboard.csv"
tab_names = ["Notebook", "Figures gallery", "Outline"]
has_board = leaderboard_path.exists()
if has_board:
    tab_names.insert(0, "Model leaderboard")
tabs = dict(zip(tab_names, st.tabs(tab_names)))

# --------------------------------------------------------------------------- tabs
if has_board:
    with tabs["Model leaderboard"]:
        board = pd.read_csv(leaderboard_path)
        best = board.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best model", best["Model Name"].split(" (")[0])
        c2.metric("Test ROC-AUC", f"{best['Test ROC-AUC']:.4f}")
        c3.metric("CV ROC-AUC", best["ROC-AUC CV (mean ± std)"])
        c4.metric("F1 @ tuned threshold", f"{best['F1@tuned']:.4f}")
        st.dataframe(board.style.format(precision=4).highlight_max(
            subset=["Test ROC-AUC", "F1@tuned"], color="#c7e9c0"), use_container_width=True, hide_index=True)
        chart = board.set_index(board["Model Name"].str.split(" \\(").str[0])[["Test ROC-AUC"]]
        st.bar_chart(chart, horizontal=True)

with tabs["Notebook"]:
    titles = [("— " * (s["level"] - 1)) + s["title"] for s in sections]
    pick = st.selectbox("Jump to section", ["All sections"] + titles)
    for s, t in zip(sections, titles):
        if pick in ("All sections", t):
            render_section(s, show_code, show_text)
            st.divider()

with tabs["Figures gallery"]:
    gallery(nb)

with tabs["Outline"]:
    st.markdown("\n".join(f"{'  ' * (s['level'] - 1)}- {s['title']}" for s in sections))
    meta = {"kernel": nb.metadata.get("kernelspec", {}).get("display_name", "?"),
            "nbformat": f"{nb.nbformat}.{nb.nbformat_minor}"}
    st.json(json.loads(json.dumps(meta)))
