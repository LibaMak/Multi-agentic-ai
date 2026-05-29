"""
Agentic AI Core – covers all 4 design patterns from Andrew Ng's course:
  1. Reflection  – agents that self-correct their own output
  2. Tool Use    – search, code execution, web fetch
  3. Planning    – break tasks into multi-step workflows (ReAct loop)
  4. Multi-Agent – orchestrator delegates to specialist sub-agents
"""

import os
import json
import time
import subprocess
import tempfile
from typing import Any
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

GROQ_MODEL_FAST = "llama-3.1-8b-instant"
GROQ_MODEL_BALANCED = "llama-3.3-70b-versatile"

# ──────────────────────────────────────────────
# TOOLS (Pattern 2: Tool Use)
# ──────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute Python code and return stdout/stderr. Use for calculations, data processing, or generating results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute"}
                },
                "required": ["code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information. Returns a simulated summary of top results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_file",
            "description": "Save text content to a file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["filename", "content"]
            }
        }
    }
]


def groq_chat(model: str, system: str, messages: list[dict], max_tokens: int,
              tools: list | None = None):
    request_messages = []
    if system:
        request_messages.append({"role": "system", "content": system})
    request_messages.extend(messages)

    kwargs = {
        "model": model,
        "messages": request_messages,
        "max_tokens": max_tokens,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    return client.chat.completions.create(**kwargs)

def run_python(code: str) -> str:
    """Safely execute Python in a subprocess and capture output."""
    try:
        compile(code, "<agent-generated>", "exec")
    except SyntaxError as e:
        return f"ERROR: SyntaxError: {e.msg} (line {e.lineno})"

    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(code)
        fname = f.name
    try:
        result = subprocess.run(
            ["python3", fname],
            capture_output=True, text=True, timeout=15
        )
        output = result.stdout or result.stderr or "(no output)"
        return output[:2000]  # cap to avoid huge token cost
    except subprocess.TimeoutExpired:
        return "ERROR: Code execution timed out (>15s)"
    except Exception as e:
        return f"ERROR: {e}"
    finally:
        os.remove(fname)

def web_search(query: str) -> str:
    """
    Stub – in production replace with SerpAPI / Tavily / Brave Search.
    Returns a realistic-looking mock result for demo purposes.
    """
    return (
        f"[Search results for '{query}']\n"
        "1. Wikipedia – introductory overview with background and history.\n"
        "2. ArXiv 2024 – recent research paper with benchmark results.\n"
        "3. Official docs – API reference and usage examples.\n"
        "(Tip: swap this stub with a real search API via requests + API key.)"
    )

def save_file(filename: str, content: str) -> str:
    path = os.path.join("/tmp", filename)
    with open(path, "w") as f:
        f.write(content)
    return f"Saved to {path}"

def execute_tool(name: str, inputs: dict) -> str:
    if name == "run_python":
        return run_python(inputs["code"])
    elif name == "web_search":
        return web_search(inputs["query"])
    elif name == "save_file":
        return save_file(inputs["filename"], inputs["content"])
    return f"Unknown tool: {name}"


def parse_tool_call(text: str) -> tuple[str, dict] | None:
    marker = "TOOL_CALL:"
    if marker not in text:
        return None
    payload = text.split(marker, 1)[1].strip()
    try:
        data = json.loads(payload)
    except Exception:
        return None
    name = data.get("name")
    arguments = data.get("arguments") or {}
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    return name, arguments


# ──────────────────────────────────────────────
# PATTERN 3: PLANNING — ReAct Agent Loop
# ──────────────────────────────────────────────

def react_agent(task: str, max_steps: int = 8) -> str:
    """
    ReAct (Reason + Act) loop.
    The model thinks step-by-step, calls tools, observes results,
    and repeats until it signals a final answer.
    """
    print(f"\n{'='*60}")
    print(f"[PLANNER] Task: {task}")
    print(f"{'='*60}")

    messages = [{"role": "user", "content": task}]
    system = (
        "You are a planning agent. For each step:\n"
        "1. THINK: reason about what to do next.\n"
        "2. ACT: either give a final answer or request exactly one tool.\n"
        "If you need a tool, output exactly one line in this format:\n"
        "TOOL_CALL: {\"name\": \"web_search\", \"arguments\": {\"query\": \"...\"}}\n"
        "or\n"
        "TOOL_CALL: {\"name\": \"run_python\", \"arguments\": {\"code\": \"...\"}}\n"
        "or\n"
        "TOOL_CALL: {\"name\": \"save_file\", \"arguments\": {\"filename\": \"...\", \"content\": \"...\"}}\n"
        "Do not use XML tags, markdown fences, or any other function-call format.\n"
        "When done, respond with 'FINAL ANSWER: ...'."
    )

    t0 = time.time()
    total_tokens = 0

    for step in range(max_steps):
        response = groq_chat(
            model=GROQ_MODEL_BALANCED,
            max_tokens=1500,
            system=system,
            messages=messages,
        )
        usage = response.usage
        total_tokens += getattr(usage, "prompt_tokens", 0) + getattr(usage, "completion_tokens", 0)

        # collect text and tool calls from the response
        reply_content = []
        choice = response.choices[0].message
        text = choice.content or ""
        if text:
            reply_content.append(text)
            print(f"\n[Step {step+1}] {text[:300]}")

        messages.append({"role": "assistant", "content": text})

        tool_request = parse_tool_call(text)

        # check stop condition
        full_text = " ".join(reply_content)
        if tool_request is None and "FINAL ANSWER:" in full_text:
            latency = round(time.time() - t0, 2)
            print(f"\n✅ Done in {step+1} steps | {latency}s | ~{total_tokens} tokens")
            return full_text.split("FINAL ANSWER:")[-1].strip()

        # execute tools and feed results back
        if tool_request:
            tool_name, inputs = tool_request
            result = execute_tool(tool_name, inputs)
            print(f"  🔧 Tool '{tool_name}' → {result[:200]}")
            messages.append({
                "role": "user",
                "content": (
                    f"Tool result for {tool_name}:\n{result}\n\n"
                    "Continue. If finished, respond with FINAL ANSWER: ..."
                ),
            })

    return "Max steps reached without a final answer."


# ──────────────────────────────────────────────
# PATTERN 1: REFLECTION — Self-Correcting Agent
# ──────────────────────────────────────────────

def reflection_agent(task: str, draft: str, max_rounds: int = 2) -> str:
    """
    Critic-Revise loop: one agent drafts, another critiques,
    the first revises. Repeats up to max_rounds.
    """
    print(f"\n{'='*60}")
    print("[REFLECTION] Starting critic-revise loop")
    print(f"{'='*60}")

    for rnd in range(max_rounds):
        # Critic pass
        critique_resp = groq_chat(
            model=GROQ_MODEL_BALANCED,
            max_tokens=600,
            system=(
                "You are a strict quality critic. "
                "List specific, actionable improvements for the draft below. "
                "Be concise. If the draft is already excellent, say 'APPROVED'."
            ),
            messages=[
                {"role": "user", "content": f"Task: {task}\n\nDraft:\n{draft}"}
            ]
        )
        critique = critique_resp.choices[0].message.content or ""
        print(f"\n[Round {rnd+1}] Critique: {critique[:300]}")

        if "APPROVED" in critique:
            print("  ✅ Draft approved by critic.")
            break

        # Revision pass
        revise_resp = groq_chat(
            model=GROQ_MODEL_BALANCED,
            max_tokens=1000,
            system="You are a skilled writer. Revise the draft based on the critique.",
            messages=[
                {"role": "user", "content": (
                    f"Original task: {task}\n\n"
                    f"Current draft:\n{draft}\n\n"
                    f"Critique:\n{critique}\n\n"
                    "Produce an improved version."
                )}
            ]
        )
        draft = revise_resp.choices[0].message.content or ""
        print(f"  📝 Revised draft (first 200 chars): {draft[:200]}")

    return draft


# ──────────────────────────────────────────────
# PATTERN 4: MULTI-AGENT — Orchestrator + Specialists
# ──────────────────────────────────────────────

def researcher_agent(topic: str) -> str:
    """Specialist: gathers background info using web_search tool."""
    print(f"\n  [Researcher] Researching: {topic}")
    result = react_agent(
        f"Search for key facts about '{topic}'. Use the web_search tool. "
        f"Summarise in 3-5 bullet points. FINAL ANSWER: <bullets>",
        max_steps=3
    )
    return result

def coder_agent(spec: str) -> str:
    """Specialist: writes and tests Python code for a given spec."""
    print(f"\n  [Coder] Building: {spec}")
    result = react_agent(
        f"Write Python code for: {spec}. "
        "When calling run_python, only send valid Python code. "
        "Do not use markdown fences. Avoid malformed quoting, keep string literals valid, "
        "and if you print multi-line text, use separate print calls or explicit \\n escapes. "
        "After tool feedback, fix any syntax or runtime errors before finishing. "
        "FINAL ANSWER: <working code>",
        max_steps=4
    )
    return result

def writer_agent(task: str, context: str) -> str:
    """Specialist: produces polished written output."""
    resp = groq_chat(
        model=GROQ_MODEL_BALANCED,
        max_tokens=800,
        system="You are a technical writer. Produce clear, structured output.",
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nTask: {task}"}]
    )
    return resp.choices[0].message.content or ""

def orchestrator(goal: str) -> str:
    """
    Orchestrator breaks the goal into sub-tasks, delegates to specialists,
    then assembles and reflects on the final output.
    """
    print(f"\n{'='*60}")
    print(f"[ORCHESTRATOR] Goal: {goal}")
    print(f"{'='*60}")

    # Step 1 – Plan
    plan_resp = groq_chat(
        model=GROQ_MODEL_BALANCED,
        max_tokens=400,
        system="You are a project manager. Break the goal into exactly 3 sub-tasks: research, code, write. Return JSON array.",
        messages=[{"role": "user", "content": f"Goal: {goal}"}]
    )
    raw = plan_resp.choices[0].message.content or ""
    try:
        start, end = raw.index("["), raw.rindex("]") + 1
        subtasks = json.loads(raw[start:end])
    except Exception:
        subtasks = [
            f"Research background on: {goal}",
            f"Write Python code demonstrating: {goal}",
            f"Summarise findings for: {goal}"
        ]
    print(f"\n[Plan] Sub-tasks: {subtasks}")

    # Step 2 – Delegate
    research  = researcher_agent(subtasks[0])
    code      = coder_agent(subtasks[1])
    combined  = f"Research:\n{research}\n\nCode:\n{code}"

    # Step 3 – Write + Reflect
    draft = writer_agent(subtasks[2], combined)
    final = reflection_agent(goal, draft, max_rounds=2)

    return final


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    goal = (
        "Build a Python function that fetches the top 5 Hacker News stories "
        "and prints their titles and scores. Research the HN API, write the code, "
        "and summarise the approach."
    )
    result = orchestrator(goal)
    print("\n" + "="*60)
    print("FINAL OUTPUT:")
    print("="*60)
    print(result)