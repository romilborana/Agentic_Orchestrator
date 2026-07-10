# Agentic Task Orchestrator

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-orange.svg)

A multi-step autonomous agent built with LangGraph, Pydantic, and Groq (Llama-3.3-70B). Instead of a single-shot "ReAct" prompt, the system explicitly separates **Planning**, **Execution**, and **Synthesis** into dedicated graph nodes with typed state passed between them.

This repo is a working personal project, developed incrementally through a series of notebooks (`01`–`07`) that build up each capability in isolation, before being assembled into a single runnable agent in `run_demo.py`.

---

## What this actually does

1. **Plan** — Given a task, an LLM (via `.with_structured_output()` and a Pydantic schema) breaks it into a list of concrete, tool-executable steps. This guarantees the executor receives a clean list, not a string that needs regex parsing.
2. **Execute** — Each step is run through a tool-bound LLM. If the LLM calls `search_tool`, the tool runs and the result is appended to state. Tool/API errors are caught and converted into a message the LLM can read and react to, instead of crashing the run.
3. **Synthesize** — Once the plan is empty, a final node reads the full message history and writes a single coherent answer.

Routing between nodes is handled by explicit Python functions (conditional edges) that inspect state — e.g. "is the plan list empty yet?" — rather than letting the LLM decide when to stop.

---

## Architecture

```mermaid
graph TD
    Start((Task Input)) --> Planner[Planner Node]
    Planner -- "Structured plan (Pydantic)" --> Executor[Executor Node]
    Executor -- "Tool call + result" --> CheckPlan{Plan empty?}
    CheckPlan -- "No" --> Executor
    CheckPlan -- "Yes" --> FinalWriter[Final Writer Node]
    FinalWriter --> Output((Final Answer))
```

---

## Repo structure

| File | What it covers |
|---|---|
| `01_environment.ipynb` | API key setup, base LLM connection test |
| `02_tool_development.ipynb` | Writing a Pydantic-typed tool (`calculator_tool`), binding tools to an LLM |
| `03_memory.ipynb` | State schema design; a standalone ChromaDB semantic-memory demo (not yet wired into the main agent — see Limitations) |
| `04_langgraph.ipynb` | Core StateGraph pattern: planner → executor → conditional routing, with a mocked reflection/retry node |
| `05_agent.ipynb` | Assembles planner, tool-bound executor, and final writer into one working graph |
| `06_evaluation.ipynb` | LLM-as-a-judge scoring on 2 hardcoded examples; a metrics schema for tracking latency/cost/tool failures |
| `07_demo.ipynb` | Simulated streaming output for a UI (mocked, not connected to the real graph) |
| `run_demo.py` | The actual runnable agent — Planner → Executor → Final Writer via LangGraph, using Groq/Llama-3.3-70B |

---

## Setup & running

```bash
git clone <your-repo-url>
cd agentic_orchestrator

pip install -r requirements.txt
# requires: langchain-groq, langgraph, pydantic, python-dotenv

# Create a .env file with:
# GROQ_API_KEY=your_key_here

python run_demo.py
```

Currently runs a single hardcoded task (`"Who is the founder of python?"`). To try other tasks, edit `task_input` in `run_demo.py`.

---

## Design choices & tradeoffs

- **Separate Planner/Executor/Final-Writer nodes instead of a single ReAct loop** — costs more API calls and latency, but makes each step debuggable and keeps the planner from just answering directly (enforced by system prompt: "NEVER answer directly").
- **Pydantic `with_structured_output()` for planning** — guarantees the executor gets a real Python list instead of parsing free-text output.
- **Tool errors returned as strings, not raised** — lets the agent "see" the failure and react in the next step instead of crashing the whole run.
- **Groq/Llama-3.3-70B instead of GPT-4o** — much cheaper/faster for iteration; tradeoff is occasional malformed tool-call formatting (handled with a try/except around tool invocation).

---

## Honest limitations (current state)

This is a personal learning project, not a deployed system. To be upfront about the gap between the notebooks and the real thing:

- **No FastAPI or web server.** Everything runs as a local Python script.
- **No Docker setup.**
- **No persistent checkpointing.** State exists only for the duration of one `python run_demo.py` run.
- **Semantic memory (ChromaDB) is demoed separately in `03_memory.ipynb` but not yet integrated into `run_demo.py`'s state.**
- **No retry/reflection loop in the running agent.** `04_langgraph.ipynb` prototypes this pattern, but `run_demo.py` only does inline try/except error handling — there's no dedicated reflection node making retry decisions yet.
- **Evaluation is currently 2 hardcoded examples**, not a benchmark suite. Any success-rate numbers would need to be generated against a real, varied task set before being reported anywhere.
- **Tested against one task.** Generalization to more complex, multi-hop, or ambiguous tasks hasn't been verified yet.

## Planned next steps

- [ ] Wire the reflection/retry node from `04_langgraph.ipynb` into `run_demo.py` so error recovery actually runs, not just exists as a separate prototype
- [ ] Integrate ChromaDB semantic memory into the live `AgentState`
- [ ] Build a small (10–20 task) varied evaluation set and report real, reproducible success-rate numbers
- [ ] Wrap the graph in a minimal FastAPI endpoint (`/agent/stream`) for actual streaming output
- [ ] Add SQLite-backed checkpointing for pause/resume

---
*A learning project exploring LangGraph-based multi-step agents. Built incrementally; see notebooks for the reasoning behind each design decision.*
