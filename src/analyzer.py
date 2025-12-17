import json
import time
from pathlib import Path
from typing import Optional, Tuple

from schemas import CaseRecord, CaseAnalysis
from prompts import TASK_PROMPT, JSON_OUTPUT_RULES
from json_utils import extract_json
from audit_logger import log_event
from policy_retriever import load_policy_texts, retrieve_policy_snippets


# -------------------------------------------------
# Helpers
# -------------------------------------------------

def load_taxonomy(path: Path | str) -> dict:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_entities(entities):
    """
    Ensure entities is List[str].
    Converts dict entities into stable strings.
    """
    out = []
    for e in entities or []:
        if isinstance(e, str):
            out.append(e)
        elif isinstance(e, dict):
            t = e.get("type", "")
            v = e.get("value", "")
            if t and v:
                out.append(f"{t}:{v}")
            else:
                out.append(json.dumps(e, sort_keys=True))
        else:
            out.append(str(e))
    return list(dict.fromkeys(out))  # de-dup preserving order


# -------------------------------------------------
# Analyzer
# -------------------------------------------------

class CaseAnalyzer:
    def __init__(self, taxonomy: dict, policies_dir: str | Path, llm_client):
        self.taxonomy = taxonomy
        self.client = llm_client

        policies_dir = Path(policies_dir)
        self.policies = load_policy_texts(policies_dir)

    # ---------------------------------------------
    # JSON repair fallback
    # ---------------------------------------------
    def _repair_json(self, raw: str, case_id: str) -> dict:
        repair_prompt = f"""
You must return ONLY valid JSON.
Start with {{ and end with }}.
No explanations.

Fix the following text into valid JSON for case_id={case_id}.

Text:
{raw}

JSON keys required:
case_id, summary_bullets, category, priority, entities,
next_actions, draft_response, risk_flags, confidence,
grounded_policy_snippets
"""
        fixed = self.client.generate(repair_prompt)
        return extract_json(fixed)

    # ---------------------------------------------
    # Main analysis entry point
    # ---------------------------------------------
    def analyze(
        self, case: CaseRecord
    ) -> Tuple[
        Optional[CaseAnalysis],  # parsed analysis (or None)
        str,                     # raw model output
        float,                   # latency seconds
        dict,                    # usage metrics
        Optional[str],           # error (non-fatal)
    ]:

        start = time.perf_counter()
        raw_output = ""
        usage = {}
        error = None
        analysis = None

        # -----------------------------
        # Retrieve policy snippets
        # -----------------------------
        desc = (case.description or "")[:800]
        notes = (case.notes or "")[:400]

        policy_snips = retrieve_policy_snippets(
            query=f"{desc}\n{notes}",
            policies=self.policies,
            top_k=1,
        )

        policy_text = (
            "\n---\n".join(policy_snips)[:600]
            if policy_snips
            else "(none)"
        )

        # -----------------------------
        # Build prompt
        # -----------------------------
        prompt = f"""
{TASK_PROMPT.strip()}

{JSON_OUTPUT_RULES.strip()}

Case:
case_id: {case.case_id}
channel: {case.channel}
customer_type: {case.customer_type}
description: {case.description}
notes: {case.notes or ""}

Policy snippets (if any):
{policy_text}
"""

        # -----------------------------
        # Call model
        # -----------------------------
        try:
            raw_output, usage = self.client.generate_with_usage(prompt)
        except Exception as e:
            latency = time.perf_counter() - start
            error = f"LLM invocation failed: {e}"
            return None, raw_output, latency, usage, error

        latency = time.perf_counter() - start

        # -----------------------------
        # Parse JSON
        # -----------------------------
        try:
            data = extract_json(raw_output)
        except Exception as e:
            try:
                data = self._repair_json(raw_output, case.case_id)
            except Exception as repair_err:
                error = f"JSON parse + repair failed: {repair_err}"
                return None, raw_output, latency, usage, error

        # -----------------------------
        # Normalize + validate
        # -----------------------------
        try:
            data["case_id"] = case.case_id
            data["entities"] = normalize_entities(data.get("entities", []))

            analysis = CaseAnalysis(**data)

        except Exception as e:
            error = f"Pydantic validation failed: {e}"
            analysis = None

        # -----------------------------
        # Audit log (best-effort)
        # -----------------------------
        try:
            log_event({
                "case_id": case.case_id,
                "backend": getattr(self.client, "backend", ""),
                "model": getattr(self.client, "model_name", ""),
                "latency_sec": round(latency, 3),
                "usage": usage,
                "category": data.get("category"),
                "priority": data.get("priority"),
                "risk_flags": data.get("risk_flags"),
                "error": error,
            })
        except Exception:
            pass

        return analysis, raw_output, latency, usage, error
