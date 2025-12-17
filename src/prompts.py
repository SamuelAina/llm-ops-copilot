JSON_OUTPUT_RULES = """
Return ONLY valid JSON.
Do not wrap in markdown.
Do not add commentary.
Ensure arrays are arrays, strings are quoted, and confidence is a number 0-1.
"""

TASK_PROMPT = """
You are an operations casework copilot.

Given a case, produce a structured analysis for an ops team.
Use the taxonomy provided.
Use policy snippets if provided to ground recommendations.

Taxonomy categories: {categories}
Taxonomy priorities: {priorities}

Risk flags must be chosen from: ["PII", "Fraud", "Legal", "Escalate", "Security", "Outage"]

Case:
- case_id: {case_id}
- created_at: {created_at}
- channel: {channel}
- customer_type: {customer_type}
- description: {description}
- notes: {notes}

Policy snippets (optional):
{policy_snippets}

Output JSON schema:
{{
  "case_id": "...",
  "summary_bullets": ["...", "..."],
  "category": "...",
  "priority": "P0|P1|P2|P3",
  "entities": ["..."],
  "next_actions": ["..."],
  "draft_response": "...",
  "risk_flags": ["..."],
  "confidence": 0.0,
  "grounded_policy_snippets": ["..."]
}}

{json_rules}
"""
