import streamlit as st
from pathlib import Path
import pandas as pd
import traceback

from config import LLMConfig
from schemas import CaseRecord
from analyzer import CaseAnalyzer, load_taxonomy
from llm_backends import HFClient, OllamaClient, OpenAIClient

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(
    page_title="LLM Ops / Casework Copilot",
    layout="wide",
)

st.title("LLM Ops / Casework Copilot")
st.caption("Multi-backend AI case analysis with evaluation-grade observability")

# -------------------------------------------------
# Load config + data
# -------------------------------------------------
cfg = LLMConfig.from_env()

DATA_DIR = Path("data")
taxonomy = load_taxonomy(DATA_DIR / "taxonomy.json")
policies_dir = DATA_DIR / "policies"

cases_df = pd.read_csv(DATA_DIR / "sample_cases.csv")

# -------------------------------------------------
# Backend selection (DEFAULT = OLLAMA)
# -------------------------------------------------
st.sidebar.header("LLM Backend")

backend_label = st.sidebar.selectbox(
    "Select backend",
    [
        "Ollama",
        "OpenAI",
        "HuggingFace",
    ],
    index=0,  # DEFAULT → Ollama
)

@st.cache_resource
def get_ollama_client():
    return OllamaClient(cfg)

@st.cache_resource
def get_hf_client():
    return HFClient(cfg)

@st.cache_resource
def get_openai_client():
    return OpenAIClient(cfg)

if backend_label.startswith("Ollama"):
    llm_client = get_ollama_client()
elif backend_label.startswith("OpenAI"):
    llm_client = get_openai_client()
else:
    llm_client = get_hf_client()

# -------------------------------------------------
# Status
# -------------------------------------------------
st.markdown(
    f"**Backend:** `{llm_client.backend}`  \n"
    f"**Model:** `{llm_client.model_name}`"
)

# -------------------------------------------------
# Health check
# -------------------------------------------------
with st.expander("Backend health check", expanded=False):
    if st.button("Run health check"):
        try:
            st.json(llm_client.health())
        except Exception as e:
            st.error(str(e))

# -------------------------------------------------
# Case selection (preloaded CSV)
# -------------------------------------------------
st.subheader("Case Selection")

case_id = st.selectbox(
    "Choose a case",
    cases_df["case_id"].tolist(),
)

row = cases_df[cases_df["case_id"] == case_id].iloc[0]

# -------------------------------------------------
# Case input (editable)
# -------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    channel = st.selectbox(
        "Channel",
        ["email", "chat", "phone", "portal"],
        index=["email", "chat", "phone", "portal"].index(row.channel),
    )

    customer_type = st.selectbox(
        "Customer Type",
        ["retail", "business"],
        index=["retail", "business"].index(row.customer_type),
    )

with col2:
    created_at = row.created_at

description = st.text_area(
    "Description",
    row.description,
    height=120,
)

notes = st.text_area(
    "Notes",
    row.notes if isinstance(row.notes, str) else "",
    height=120,
)

# -------------------------------------------------
# Analyzer
# -------------------------------------------------
analyzer = CaseAnalyzer(
    taxonomy=taxonomy,
    policies_dir=str(policies_dir),
    llm_client=llm_client,
)

# -------------------------------------------------
# Run analysis
# -------------------------------------------------
st.subheader("Analysis")

if st.button("Analyze case"):
    case = CaseRecord(
        case_id=case_id,
        created_at=created_at,
        channel=channel,
        customer_type=customer_type,
        description=description,
        notes=notes,
    )

    with st.spinner("Running analysis..."):
        try:
            analysis, raw_output, latency, usage, error = analyzer.analyze(case)

            # ---------- Structured output ----------
            if analysis:
                st.success("Analysis completed")
                st.json(analysis.model_dump())
            else:
                st.warning("No structured analysis produced")

            # ---------- Metrics ----------
            st.markdown("### Runtime Metrics")
            cols = st.columns(3)
            cols[0].metric("Latency (s)", f"{latency:.2f}" if latency else "n/a")
            cols[1].metric("Prompt tokens", usage.get("prompt_tokens", "n/a"))
            cols[2].metric("Completion tokens", usage.get("completion_tokens", "n/a"))

            # ---------- Raw output ----------
            with st.expander("Raw model output", expanded=True):
                st.code(raw_output or "(empty)", language="json")

            # ---------- Error (non-fatal) ----------
            if error:
                st.error("Model output error")
                st.code(error)

        except Exception as e:
            st.error("Unhandled application error")
            st.code(traceback.format_exc())
