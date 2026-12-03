# src/tools.py
DOCS = {
    "fca_smcr": "SM&CR holds senior managers accountable for prescribed responsibilities and conduct rules.",
    "uk_gdpr_art5": "UK GDPR Article 5 requires lawfulness, fairness, transparency, purpose limitation, and data minimisation.",
}


def search_policy_docs(query: str) -> str:
    q = query.lower()
    hits = [v for k, v in DOCS.items() if any(w in q for w in k.split("_")) or any(w in v.lower() for w in q.split()[:3])]
    return "\n".join(hits) if hits else "No matching policy clause found."


def calculate_ratio(numerator: float, denominator: float) -> str:
    if denominator == 0:
        return "Error: division by zero"
    return f"{numerator / denominator:.4f}"