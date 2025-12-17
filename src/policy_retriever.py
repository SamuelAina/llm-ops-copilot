from pathlib import Path

def load_policy_texts(policies_dir: Path) -> list[str]:
    if not policies_dir.exists():
        return []
    return [p.read_text(encoding="utf-8") for p in policies_dir.glob("*.txt")]

def retrieve_policy_snippets(query: str, policies: list[str], top_k: int = 1):
    return policies[:top_k]
