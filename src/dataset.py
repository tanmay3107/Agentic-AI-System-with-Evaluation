# src/dataset.py
SAMPLES = [
    {
        "prompt": "Classify risk: Firm failed to reconcile client money daily under CASS 7.",
        "context": "CASS 7 requires daily internal and external client money reconciliations.",
        "answer": "High Risk - CASS 7 reconciliation breach",
    },
    {
        "prompt": "Classify risk: Routine quarterly governance pack submitted on schedule.",
        "context": "Governance boards review risk reporting quarterly without exceptions.",
        "answer": "Low Risk - Routine governance reporting",
    },
    {
        "prompt": "Classify risk: Unpatched critical vulnerability exposed on customer portal.",
        "context": "Operational resilience rules require timely remediation of critical flaws.",
        "answer": "High Risk - Operational resilience exposure",
    },
]