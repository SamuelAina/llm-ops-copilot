import json
from datetime import datetime
from config import LOG_DIR

def log_event(event: dict, filename: str = "audit.jsonl") -> None:
    path = LOG_DIR / filename
    event = {"timestamp": datetime.utcnow().isoformat() + "Z", **event}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
