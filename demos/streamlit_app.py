from pathlib import Path

import streamlit as st


st.set_page_config(page_title="AI Project Demos", layout="wide")
pages = {
    "rag": "Enterprise Hybrid RAG",
    "supplier": "Supplier Intelligence",
    "healthbot": "HealthBot",
    "predictguard": "PredictGuard AI",
}
requested = st.query_params.get("project", "rag")
project = requested if requested in pages else "rag"
html = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
start_project = f"<script>location.hash = '#{project}';</script>"
html = html.replace("<script>\nconst projectIds", start_project + "\n<script>\nconst projectIds", 1)
st.iframe(html)

