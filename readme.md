# Multi-Agent Research & Code Assistant
### DeepLearning.AI – Agentic AI Design Patterns | Project Submission

---

## What I Built

A **production-ready multi-agent system** in raw Python (no LangChain / AutoGen)
that takes a high-level goal and autonomously researches, codes, writes, and
self-corrects the output — all in a single run.

---

## Architecture

```
User Goal
    │
    ▼
┌─────────────────────────────────────┐
│           ORCHESTRATOR              │  ← Pattern 4: Multi-Agent
│  Decomposes goal into sub-tasks     │
└──────┬──────────┬───────────┬───────┘
       │          │           │
       ▼          ▼           ▼
  Researcher   Coder      Writer
   Agent       Agent      Agent
       │          │           │
       └──────────┴───────────┘
                  │
                  ▼
         ┌────────────────┐
         │  Reflection    │  ← Pattern 1: Reflection
         │  Critic-Revise │
         └────────────────┘
                  │
                  ▼
            Final Output
```

Each agent uses a **ReAct loop** (Pattern 3: Planning) and has access to
**tools** (Pattern 2: Tool Use): `run_python`, `web_search`, `save_file`.

---

## The 4 Design Patterns – How Each Is Implemented

### 1. Reflection (`reflection_agent`)
- A **Critic** model reviews every draft and lists specific improvements.
- A **Reviser** model rewrites the draft based on that critique.
- Loops up to N rounds; stops early when the critic responds "APPROVED".
- *Why it matters:* catches factual errors and improves coherence without human review.

### 2. Tool Use (`TOOLS` + `execute_tool`)
| Tool | Purpose |
|------|---------|
| `run_python` | Execute code in a subprocess, capture stdout/stderr |
| `web_search` | Retrieve live information (swap stub for Tavily/SerpAPI) |
| `save_file` | Persist outputs to disk |

Tools are executed locally through a lightweight text tool protocol.
The planner emits `TOOL_CALL: { ... }`, the app runs the tool, and the
result is fed back into the next reasoning step.

### 3. Planning — ReAct Loop (`react_agent`)
- Model **reasons** in text ("THINK: ...") before every action.
- Model **acts** by calling a tool OR emitting "FINAL ANSWER: ...".
- Loop runs up to `max_steps`; each tool result is fed back as an observation.
- Implements the Reason → Act → Observe cycle from the course.

### 4. Multi-Agent Systems (`orchestrator`)
| Agent | Role | Model |
|-------|------|-------|
| Orchestrator | Plans + assembles | llama-3.3-70b-versatile |
| Researcher | web_search, summarise | llama-3.3-70b-versatile |
| Coder | write + run Python | llama-3.3-70b-versatile |
| Writer | polished prose | llama-3.3-70b-versatile |
| Critic (Reflection) | quality gate | llama-3.3-70b-versatile |

Each agent is a separate function with its own system prompt, making it
independently testable and swappable.

---

## Error Analysis & Latency/Cost Optimisation (`profilier.py`)

- Every LLM call is wrapped in `profiled_call()` → records latency, tokens, cost.
- `ProfilerSession.summary()` prints total cost, avg latency, error rate.
- `recommend_model()` routes tasks to the cheapest adequate model:
  - High-volume routing/extraction → `llama-3.1-8b-instant`
  - Reflection/summarisation → `llama-3.3-70b-versatile`
  - Orchestration/complex planning → `llama-3.3-70b-versatile`

---

## How to Run

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your API key
$env:GROQ_API_KEY="gsk-..."

# 3. Run the full multi-agent pipeline
python agent.py

# 4. Run the profiler demo
python profilier.py

# 5. Run the Streamlit UI
streamlit run app.py
```

---

## Files

```
.
├── agent.py           # CLI multi-agent core (all 4 patterns)
├── app.py             # Streamlit UI (final output + collapsible agent log)
├── profilier.py       # Latency/cost profiler and model routing helper
├── requirements.txt
└── readme.md          #summary file(this file)
```

---

## Key Takeaways from the Course

1. **Reflection** dramatically improves output quality with only a ~2× token overhead.
2. **Tool Use** is the bridge between language models and real-world side effects.
3. **Planning (ReAct)** lets models tackle tasks they couldn't solve in a single pass.
4. **Multi-Agent** systems trade latency for parallelism and specialisation.
5. **Model routing** is the single highest-ROI cost optimisation: always use the smallest model that gets the job done.

---

*Course: AI Agentic Design Patterns – DeepLearning.AI / Andrew Ng*