# LLM Ops Copilot  
**A Multi-LLM Operations & Casework Copilot (RAG-ready, JSON-safe, Evaluatable)**

---

## Overview

**LLM Ops Copilot** is a production-style prototype demonstrating how Large Language Models can be safely and transparently integrated into **operations, casework, and support workflows**.

It focuses on:
- **Strict JSON outputs** for downstream automation
- **Multi-backend LLM orchestration**
- **Latency & token usage tracking**
- **Human-inspectable raw outputs**
- **Evaluation against gold cases**

This project showcases **LLM-Ops, applied GenAI architecture, and operational robustness**, not just prompt engineering.

---

## Key Features

### 🔁 Multi-LLM Backend Support
Switch dynamically in the UI between:
- **Ollama** (local inference, e.g. Qwen 2.5 Instruct, JSON mode)
- **HuggingFace (CPU)** (e.g. `microsoft/phi-2`)
- **OpenAI API** (e.g. `gpt-4o-mini`, JSON-safe mode)

All backends implement the **same interface**:
- `generate()`
- `generate_with_usage()`
- `health()`

---

### 🧱 Strict JSON Enforcement
- Models are instructed to return **only valid JSON**
- Automatic **JSON repair fallback**
- Raw model output is **always displayed**, even on failure
- Prevents silent corruption in downstream pipelines

---

### 📊 Observability & Metrics
For every invocation:
- Prompt tokens
- Completion tokens
- Latency (seconds)
- Backend + model metadata
- Full raw model output (debug view)

---

### 🧠 Casework Intelligence
Each case is analysed into:
- Category & priority
- Risk flags (Fraud, Legal, Escalation, etc.)
- Structured next actions
- Draft customer response
- Policy grounding snippets (RAG-ready)

---

### 🧪 Evaluation Harness
- `run_eval.py` compares model output against **gold cases**
- Enables regression testing across models
- Designed for CI / quality gates

---

## Architecture

```
┌──────────────────┐
│ Streamlit UI     │
│ (Model selector) │
└─────────┬────────┘
          │
┌─────────▼─────────┐
│ CaseAnalyzer      │
│ - Prompting       │
│ - JSON repair     │
│ - Validation      │
└─────────┬─────────┘
          │
┌─────────▼─────────┐
│ LLM Backends      │
│ HF | Ollama | OA  │
└─────────┬─────────┘
          │
┌─────────▼─────────┐
│ Policies / RAG    │
│ Gold cases / Eval │
└───────────────────┘
```


---

## Tech Stack

- **Python 3.10+**
- **Streamlit**
- **Pydantic v2**
- **Transformers**
- **Ollama**
- **OpenAI API**
- **Requests**
- **CSV / Markdown / JSON**

---

## Project Structure
```
llm-ops-copilot/
├── src/
│ ├── app_streamlit.py # UI + backend selection
│ ├── analyzer.py # Core analysis pipeline
│ ├── llm_backends.py # HF / Ollama / OpenAI clients
│ ├── prompts.py # JSON-safe prompts
│ ├── schemas.py # Pydantic models
│ ├── policy_retriever.py # Policy loading & retrieval
│ ├── json_utils.py # Robust JSON extraction
│ ├── audit_logger.py # Invocation logging
│ └── config.py # Env-based configuration
│
├── data/
│ ├── sample_cases.csv
│ ├── gold_cases.json
│ └── policies/
│ ├── sop_customer_complaints.md
│ └── sop_fraud_flags.md
│
├── run_eval.py
├── requirements.txt
├── .env.example
└── README.md
```


---

## Running Locally

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 2️⃣ Configure environment
```
Create a .env file:

HF_MODEL_NAME=microsoft/phi-2
MAX_NEW_TOKENS=256

OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b-instruct

OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

3️⃣ Start Ollama (optional)
```
ollama run qwen2.5:7b-instruct
```

4️⃣ Launch the app
```
streamlit run src/app_streamlit.py
```

# Why This Project Matters

This repository demonstrates:

- LLM reliability engineering

- Model abstraction & portability

- Operational safeguards for GenAI

- Evaluation-first mindset

- Production-style error handling

This is intentionally not a toy chatbot — it reflects real-world constraints in regulated, high-risk environments.

# Future Extensions

- Vector DB policy retrieval (FAISS / Chroma)

- CI-based evaluation gating

- Streaming token display

- Cost-aware routing across models

- PII redaction and audit controls

# Author

### Samuel Aina
#### Senior IT Consultant · AI / LLM Architect
### 📍 UK
#### 🔗 GitHub: https://github.com/SamuelAina