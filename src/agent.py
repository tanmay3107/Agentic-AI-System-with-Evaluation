# src/agent.py
import time
from src.guardrails import validate_input, validate_output
from src.memory import SessionMemory
from src.tools import calculate_ratio, search_policy_docs


class ResearchAgent:
    def __init__(self) -> None:
        self.memory = SessionMemory()

    def plan(self, goal: str) -> list[str]:
        steps = ["check_guardrails", "retrieve_context"]
        if any(tok in goal.lower() for tok in ["ratio", "divide", "share", "%"]):
            steps.append("compute_metric")
        steps.append("synthesize_answer")
        return steps

    def run(self, session_id: str, user_query: str) -> dict:
        t0 = time.perf_counter()
        ok_in, reason_in = validate_input(user_query)
        if not ok_in:
            return {
                "answer": f"Request rejected: {reason_in}",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "est_cost_usd": 0.0,
                "blocked": True,
                "steps": ["check_guardrails"],
            }

        plan_steps = self.plan(user_query)
        self.memory.append(session_id, "user", user_query)
        context = search_policy_docs(user_query)
        metric_note = ""
        if "compute_metric" in plan_steps:
            metric_note = f" | Ratio sample: {calculate_ratio(75.0, 100.0)}"

        answer = f"Summary: {context}{metric_note}"
        ok_out, reason_out = validate_output(answer)
        if not ok_out:
            answer = f"Fallback response due to guardrail: {reason_out}"

        self.memory.append(session_id, "assistant", answer)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        tokens_est = len((user_query + answer).split()) * 1.3
        cost_usd = round((tokens_est / 1000.0) * 0.0001, 6)  # Local/low-cost estimate

        return {
            "answer": answer,
            "latency_ms": latency_ms,
            "est_cost_usd": cost_usd,
            "blocked": False,
            "steps": plan_steps,
        }