# Mission 6 - Graph Workflow Agents (LangGraph)

An agent that loops over tools handles a lot. It does not handle everything.

It cannot easily send one case to a human and another down an automatic path.
It cannot run three checks at once. It cannot count attempts and give up after
three. And when something goes wrong, you cannot point at the step that did it.

A graph can do all of that, because you draw the steps and the arrows yourself.

By the end of this mission you will have built a workflow that classifies a
case, runs three checks in parallel, rewrites its own output until it is good
enough, stops to ask a person on the expensive decisions, and remembers where
it was if the program restarts.

## Setup (do once)

```powershell
uv sync
```

Copy `.env.example` to `.env` and paste your Groq key (free at https://console.groq.com/keys):

```text
GROQ_API_KEY=your_groq_key
```

To use DeepSeek instead, leave `GROQ_API_KEY` empty and set `DEEPSEEK_API_KEY`. Nothing else changes.

Use your own key. Free Groq keys have per-minute and per-day limits; if you see error 429, wait a minute.

## Run the setup check FIRST

```powershell
uv run 00_setup_check.py
```

It checks Python, the packages, your keys, then builds and runs a small graph
and makes one real chat call. Do not start the labs until it prints ALL GOOD.

## The lessons (run in order)

Every lab calls a model, and saves a picture of its own graph next to the lab file.

| File | The one idea it teaches |
|---|---|
| `01_nodes_and_edges.py` | A graph is functions (nodes) joined by arrows (edges). A node can call a model. |
| `02_state.py` | What travels between nodes, and how a field is replaced or added to. |
| `03_conditional_routing.py` | AI routing: the model chooses which path to take. |
| `04_cycles_and_loops.py` | An edge can point backwards. The model reviews work and sends it back. |
| `05_parallel_execution.py` | Three model calls run at the same time. |
| `06_checkpointing.py` | The workflow remembers between runs, and survives a restart. |
| `07_human_approval.py` | The model advises, the graph pauses, a person decides. |

## Run the capstone

```bash
uv run 08_capstone_gradio_app.py
```

A billing dispute desk using all of it: AI routing, parallel checks, a rewrite loop with a
limit, and Approve and Reject buttons for anything above the automatic limit. It opens on
port 7872. The payment, history and risk checks are stand-ins that return fixed text.

## The files you do not run

| File | What it is for |
|---|---|
| `models.py` | Picks the chat model (Groq, or DeepSeek if the Groq key is empty). |
| `graph_view.py` | Saves a picture of the compiled graph next to the lab file. |

## Setup troubleshooting

**`uv` is not recognised.** Install it, then reopen the terminal: `pip install uv`

**`No pyproject.toml found`.** You are in the wrong folder. Open the folder that
holds these lab files and run `uv sync` there.

**Nothing works and the keys look fine.** Check that `.env` is in *this* folder,
next to the lab files. A `.env` one folder up will not be found.

**Error 429 from Groq.** You have reached the free limit. Wait a minute and run it again.

**No PNG appeared.** The drawing needs internet. The lab prints a text diagram
instead and carries on. To skip pictures entirely, put `SAVE_GRAPH_IMAGES=false`
in your `.env`.

**I want to start clean.** Delete `workflow_state.sqlite`. It is recreated on
the next run.

## What learners build

- A graph that runs steps in order and draws its own picture.
- A state that knows which fields to replace and which to accumulate.
- AI routing that sends billing, technical and other questions down different paths.
- A loop that rewrites weak work, with a limit so it always stops.
- Three checks running together in the time one of them takes.
- A workflow that survives the program being stopped and started again.
- A refund that pauses for a human and carries on with their decision.
- All of it in one dispute desk, with the approval as a button a person actually presses.
