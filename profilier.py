"""
Performance profiler – tracks latency, token usage, and cost per agent call.
Covers the course requirement: 'error analysis and optimise for latency/cost'.
"""

import time
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Optional
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

GROQ_MODEL_FAST = "llama-3.1-8b-instant"
GROQ_MODEL_BALANCED = "llama-3.3-70b-versatile"

# Groq pricing estimates (USD per million tokens) – update as needed
PRICING = {
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "llama-3.1-8b-instant":    {"input": 0.05, "output": 0.08},
}

@dataclass
class CallRecord:
    agent:        str
    model:        str
    task_snippet: str
    latency_s:    float
    input_tokens: int
    output_tokens: int
    cost_usd:     float
    error:        Optional[str] = None

@dataclass
class ProfilerSession:
    records: list[CallRecord] = field(default_factory=list)

    def add(self, record: CallRecord):
        self.records.append(record)

    def summary(self) -> dict:
        if not self.records:
            return {}
        total_cost    = sum(r.cost_usd     for r in self.records)
        total_latency = sum(r.latency_s    for r in self.records)
        total_in      = sum(r.input_tokens  for r in self.records)
        total_out     = sum(r.output_tokens for r in self.records)
        errors        = [r for r in self.records if r.error]
        return {
            "calls":          len(self.records),
            "total_cost_usd": round(total_cost, 5),
            "total_latency_s": round(total_latency, 2),
            "avg_latency_s":  round(total_latency / len(self.records), 2),
            "total_tokens":   total_in + total_out,
            "error_rate":     f"{len(errors)}/{len(self.records)}",
            "errors":         [r.task_snippet for r in errors],
        }

    def print_report(self):
        s = self.summary()
        print("\n" + "="*55)
        print("  PROFILER REPORT")
        print("="*55)
        for k, v in s.items():
            print(f"  {k:<20}: {v}")
        print("="*55)

    def save(self, path: str = "profile_report.json"):
        with open(path, "w") as f:
            json.dump([asdict(r) for r in self.records], f, indent=2)
        print(f"Report saved to {path}")


# ──────────────────────────────────────────────
# Profiled wrapper around any LLM call
# ──────────────────────────────────────────────

session = ProfilerSession()

def profiled_call(agent: str, model: str, messages: list,
                  system: str = "", tools: list | None = None) -> str:
    """
    Drop-in replacement for client.chat.completions.create().
    Records latency, tokens, and cost automatically.
    """
    request_messages = []
    if system:
        request_messages.append({"role": "system", "content": system})
    request_messages.extend(messages)

    kwargs = dict(model=model, max_tokens=1000, messages=request_messages)
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    t0 = time.time()
    error = None
    try:
        resp = client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        input_tok = getattr(resp.usage, "prompt_tokens", 0)
        output_tok = getattr(resp.usage, "completion_tokens", 0)
    except Exception as e:
        text = ""
        input_tok = output_tok = 0
        error = str(e)

    latency = round(time.time() - t0, 3)
    pricing = PRICING.get(model, {"input": 3.0, "output": 15.0})
    cost = (input_tok / 1e6) * pricing["input"] + (output_tok / 1e6) * pricing["output"]

    record = CallRecord(
        agent        = agent,
        model        = model,
        task_snippet = (messages[-1]["content"] if messages else "")[:60],
        latency_s    = latency,
        input_tokens = input_tok,
        output_tokens= output_tok,
        cost_usd     = round(cost, 6),
        error        = error
    )
    session.add(record)
    return text


# ──────────────────────────────────────────────
# Cost optimisation strategy helper
# ──────────────────────────────────────────────

def recommend_model(task_type: str) -> str:
    """
    Simple heuristic for choosing the cheapest model that fits the task.

    Strategy from Andrew Ng's course:
    - Use large models only where reasoning depth matters
    - Route simple / high-volume tasks to faster, cheaper models
    """
    strategies = {
        "routing":     GROQ_MODEL_FAST,
        "extraction":  GROQ_MODEL_FAST,
        "reflection":  GROQ_MODEL_BALANCED,
        "planning":    GROQ_MODEL_BALANCED,
        "multi_agent": GROQ_MODEL_BALANCED,
    }
    model = strategies.get(task_type, GROQ_MODEL_BALANCED)
    print(f"  [Model Router] '{task_type}' → {model}")
    return model


# ──────────────────────────────────────────────
# Demo
# ──────────────────────────────────────────────

if __name__ == "__main__":
    tasks = [
        ("routing",    "Classify this ticket: 'my login is broken'"),
        ("reflection", "Critique this summary: 'AI is good and helps people'"),
        ("planning",   "Plan a 3-step workflow to scrape and analyse HN stories"),
    ]

    for task_type, prompt in tasks:
        model = recommend_model(task_type)
        result = profiled_call(
            agent   = task_type,
            model   = model,
            messages= [{"role": "user", "content": prompt}]
        )
        print(f"\n[{task_type}] → {result[:120]}")

    session.print_report()
    session.save()