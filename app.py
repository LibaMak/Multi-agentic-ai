"""
app.py — Streamlit UI for the Multi-Agent Research & Code Assistant
Run with: streamlit run app.py
"""

import json
import os
import subprocess
import tempfile

import streamlit as st
from groq import Groq

GROQ_MODEL_BALANCED = "llama-3.3-70b-versatile"

st.set_page_config(
    page_title="Agentic AI Lab",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

.stApp {
    background-color: #0d0f14;
    color: #e8eaf0;
}

section[data-testid="stSidebar"] {
    background-color: #13161e;
    border-right: 1px solid #1e2230;
}

h1, h2, h3 {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
}

.final-output {
    background: #13161e;
    border: 1px solid #00e5ff33;
    border-radius: 8px;
    padding: 20px 24px;
    font-size: 0.92rem;
    line-height: 1.7;
    color: #cfd8dc;
    white-space: pre-wrap;
}

textarea {
    font-family: 'JetBrains Mono', monospace !important;
    background-color: #13161e !important;
    color: #e8eaf0 !important;
    border: 1px solid #1e2230 !important;
}

.stButton > button {
    background: linear-gradient(135deg, #00e5ff22, #00e5ff11);
    border: 1px solid #00e5ff55;
    color: #00e5ff;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    border-radius: 6px;
    padding: 10px 28px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #00e5ff44, #00e5ff22);
    border-color: #00e5ff;
    box-shadow: 0 0 20px #00e5ff33;
}

.stTextInput > div > input {
    background-color: #13161e !important;
    color: #e8eaf0 !important;
    border: 1px solid #1e2230 !important;
    font-family: 'JetBrains Mono', monospace;
}
</style>
""",
    unsafe_allow_html=True,
)


def groq_chat(client, model, system, messages, max_tokens):
    request_messages = []
    if system:
        request_messages.append({"role": "system", "content": system})
    request_messages.extend(messages)

    return client.chat.completions.create(
        model=model,
        messages=request_messages,
        max_tokens=max_tokens,
    )


def text_with_continuation(client, model, system, messages, max_tokens, first_resp=None, max_continuations=2):
    resp = first_resp or groq_chat(client, model, system, messages, max_tokens)
    text = resp.choices[0].message.content or ""
    finish_reason = getattr(resp.choices[0], "finish_reason", None)

    convo = list(messages)
    if text:
        convo.append({"role": "assistant", "content": text})

    for _ in range(max_continuations):
        if finish_reason != "length":
            break
        cont = groq_chat(
            client,
            model=model,
            system=system,
            messages=convo + [{
                "role": "user",
                "content": "Continue exactly from where you stopped. Do not repeat prior text.",
            }],
            max_tokens=max_tokens,
        )
        cont_text = cont.choices[0].message.content or ""
        if not cont_text:
            break
        text += cont_text
        finish_reason = getattr(cont.choices[0], "finish_reason", None)
        convo.append({"role": "assistant", "content": cont_text})

    return text


def run_python_tool(code: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(code)
        fname = f.name
    try:
        result = subprocess.run(["python", fname], capture_output=True, text=True, timeout=15)
        return (result.stdout or result.stderr or "(no output)")[:1500]
    except subprocess.TimeoutExpired:
        return "ERROR: timed out"
    except Exception as e:
        return f"ERROR: {e}"
    finally:
        os.remove(fname)


def web_search_tool(query: str) -> str:
    return (
        f"[Search: '{query}']\n"
        "1. Wikipedia – overview and background.\n"
        "2. ArXiv 2024 – recent research benchmarks.\n"
        "3. Official docs – API reference.\n"
        "(Replace stub with Tavily/SerpAPI for live results.)"
    )


def save_file_tool(filename: str, content: str) -> str:
    path = os.path.join(tempfile.gettempdir(), filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Saved → {path}"


def execute_tool(name: str, inputs: dict) -> str:
    if name == "run_python":
        return run_python_tool(inputs["code"])
    if name == "web_search":
        return web_search_tool(inputs["query"])
    if name == "save_file":
        return save_file_tool(inputs["filename"], inputs["content"])
    return f"Unknown tool: {name}"


def parse_tool_call(text: str):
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


def add_log(logs: list[str], agent: str, message: str):
    logs.append(f"[{agent}] {message}")


def react_agent_ui(client, task: str, logs: list[str], agent_name: str, max_steps: int = 6) -> str:
    messages = [{"role": "user", "content": task}]
    add_log(logs, agent_name, f"Task: {task[:140]}")
    system = (
        "You are a planning agent. Think step by step. "
        "If you need a tool, output exactly one line in this format:\n"
        "TOOL_CALL: {\"name\": \"web_search\", \"arguments\": {\"query\": \"...\"}}\n"
        "or\n"
        "TOOL_CALL: {\"name\": \"run_python\", \"arguments\": {\"code\": \"...\"}}\n"
        "or\n"
        "TOOL_CALL: {\"name\": \"save_file\", \"arguments\": {\"filename\": \"...\", \"content\": \"...\"}}\n"
        "Do not use XML tags, markdown fences, or native function-call syntax. "
        "When done, respond with 'FINAL ANSWER: ...'."
    )

    for step in range(max_steps):
        resp = groq_chat(
            client,
            model=GROQ_MODEL_BALANCED,
            max_tokens=1200,
            system=system,
            messages=messages,
        )
        text = resp.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": text})
        if text:
            add_log(logs, agent_name, f"Step {step + 1}: {text[:180].replace(chr(10), ' ')}")

        if "FINAL ANSWER:" in text and parse_tool_call(text) is None:
            add_log(logs, agent_name, "Completed with final answer")
            return text.split("FINAL ANSWER:", 1)[-1].strip()

        tool_request = parse_tool_call(text)
        if tool_request:
            tool_name, inputs = tool_request
            add_log(logs, agent_name, f"Tool call: {tool_name} {str(inputs)[:120]}")
            result = execute_tool(tool_name, inputs)
            add_log(logs, agent_name, f"Tool result: {result[:180].replace(chr(10), ' ')}")
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Tool result for {tool_name}:\n{result}\n\n"
                        "Continue. If finished, respond with FINAL ANSWER: ..."
                    ),
                }
            )

    add_log(logs, agent_name, "Stopped: max steps reached")
    return "Max steps reached without a final answer."


def reflection_agent_ui(client, task: str, draft: str, logs: list[str], max_rounds: int = 2) -> str:
    for rnd in range(max_rounds):
        crit_resp = groq_chat(
            client,
            model=GROQ_MODEL_BALANCED,
            max_tokens=500,
            system=(
                "You are a strict quality critic. "
                "List specific improvements or say 'APPROVED' if perfect."
            ),
            messages=[{"role": "user", "content": f"Task: {task}\n\nDraft:\n{draft}"}],
        )
        critique = crit_resp.choices[0].message.content or ""
        add_log(logs, "Critic", f"Round {rnd + 1}: {critique[:180].replace(chr(10), ' ')}")
        if "APPROVED" in critique:
            add_log(logs, "Critic", "Approved draft")
            break

        rev_resp = groq_chat(
            client,
            model=GROQ_MODEL_BALANCED,
            max_tokens=1800,
            system=(
                "You are a skilled writer. Revise based on the critique. "
                "Preserve detail and completeness unless the critique asks to remove content."
            ),
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Task: {task}\n\nDraft:\n{draft}\n\nCritique:\n{critique}\n\nRevise:"
                    ),
                }
            ],
        )
        draft = text_with_continuation(
            client,
            model=GROQ_MODEL_BALANCED,
            system=(
                "You are a skilled writer. Revise based on the critique. "
                "Preserve detail and completeness unless the critique asks to remove content."
            ),
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Task: {task}\n\nDraft:\n{draft}\n\nCritique:\n{critique}\n\nRevise:"
                    ),
                }
            ],
            max_tokens=1800,
            first_resp=rev_resp,
            max_continuations=2,
        )
        add_log(logs, "Writer", f"Revision {rnd + 1}: {draft[:180].replace(chr(10), ' ')}")
    return draft


def run_orchestrator(client, goal: str, logs: list[str]) -> str:
    add_log(logs, "Orchestrator", f"Goal: {goal[:180]}")
    plan_resp = groq_chat(
        client,
        model=GROQ_MODEL_BALANCED,
        max_tokens=400,
        system="Break the goal into 3 sub-tasks: research, code, write. Return a JSON array of strings.",
        messages=[{"role": "user", "content": f"Goal: {goal}"}],
    )
    raw = plan_resp.choices[0].message.content or ""
    try:
        start, end = raw.index("["), raw.rindex("]") + 1
        subtasks = json.loads(raw[start:end])
    except Exception:
        subtasks = [
            f"Research background on: {goal}",
            f"Write Python code for: {goal}",
            f"Summarise findings for: {goal}",
        ]
    add_log(logs, "Orchestrator", f"Plan: {subtasks}")

    research = react_agent_ui(client, subtasks[0], logs, "Researcher", max_steps=3)
    code = react_agent_ui(client, subtasks[1], logs, "Coder", max_steps=4)

    context = f"Research:\n{research}\n\nCode:\n{code}"
    write_resp = groq_chat(
        client,
        model=GROQ_MODEL_BALANCED,
        max_tokens=2200,
        system="You are a technical writer. Produce clear, structured output.",
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nTask: {subtasks[2]}"}],
    )
    draft = text_with_continuation(
        client,
        model=GROQ_MODEL_BALANCED,
        system="You are a technical writer. Produce clear, structured output.",
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nTask: {subtasks[2]}"}],
        max_tokens=2200,
        first_resp=write_resp,
        max_continuations=2,
    )
    add_log(logs, "Writer", f"Draft: {draft[:180].replace(chr(10), ' ')}")

    final = reflection_agent_ui(client, goal, draft, logs, max_rounds=2)
    add_log(logs, "Orchestrator", "Finished")
    return final


with st.sidebar:
    st.markdown("## ⚙️ Config")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        placeholder="gsk-...",
    )
    st.divider()
    st.markdown("**Patterns active**")
    st.markdown("✅ Reflection  \n✅ Tool Use  \n✅ Planning (ReAct)  \n✅ Multi-Agent")
    st.divider()
    st.markdown("**Model**")
    st.code(GROQ_MODEL_BALANCED, language="text")


st.markdown("# 🤖 Agentic AI Lab")
st.markdown(
    "<div style='color:#546e7a;font-size:0.9rem;margin-bottom:1.5rem;'>"
    "Multi-agent system covering all 4 design patterns from Andrew Ng's course</div>",
    unsafe_allow_html=True,
)

goal_input = st.text_area(
    "🎯 Enter your goal",
    height=100,
    placeholder="e.g. Fetch the top 5 Hacker News stories and summarise the approach…",
)

run_btn = st.button("▶ Run Agents", use_container_width=True)

if run_btn and goal_input.strip():
    if not api_key:
        st.error("⚠️ Please enter your Groq API key in the sidebar.")
        st.stop()

    client = Groq(api_key=api_key)
    logs: list[str] = []
    st.divider()
    with st.expander("Agent Log (click to expand)", expanded=False):
        log_box = st.empty()
        log_box.caption("No logs yet")

    st.markdown("### 🏁 Final Output")
    output_box = st.empty()

    with st.spinner("Agents working…"):
        try:
            final = run_orchestrator(client, goal_input.strip(), logs)
            log_box.code("\n".join(logs) if logs else "No logs", language="text")
            output_box.markdown(f'<div class="final-output">{final}</div>', unsafe_allow_html=True)
            st.success("✅ All agents completed successfully!")
        except Exception as err:
            log_box.code("\n".join(logs) if logs else "No logs", language="text")
            st.error(f"Something went wrong: {err}")

elif run_btn:
    st.warning("Please enter a goal first.")

st.divider()
st.markdown(
    "<div style='text-align:center;color:#37474f;font-size:0.75rem;'>"
    "Agentic AI Lab · DeepLearning.AI Course Project · Built with Groq"
    "</div>",
    unsafe_allow_html=True,
)