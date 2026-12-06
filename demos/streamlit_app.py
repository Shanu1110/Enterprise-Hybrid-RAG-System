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
navigation = """
<script>
document.querySelector('nav').addEventListener('click', event => {
  const link = event.target.closest('a[href^="#"]');
  if (!link) return;
  event.preventDefault();
  location.hash = link.getAttribute('href');
});
</script>
"""
start_project = f"<script>location.hash = '#{project}';</script>"
html = html.replace("</nav>", "</nav>" + start_project + navigation, 1)
st.iframe(html)

