from pydantic import BaseModel, Field
from typing import List
from datetime import datetime

class CaseRecord(BaseModel):
    case_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    channel: str
    customer_type: str
    description: str
    notes: str = ""

class CaseAnalysis(BaseModel):
    case_id: str
    summary_bullets: List[str]
    category: str
    priority: str
    entities: List[str]
    next_actions: List[str]
    draft_response: str
    risk_flags: List[str]
    confidence: float
    grounded_policy_snippets: List[str]
