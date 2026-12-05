"""
06 - Checkpointing: A Workflow That Remembers

A CHECKPOINTER saves the state after every step, filed under a thread_id, and loads
it back when you use the same thread_id again.

Here an insurance claim receives updates one at a time. A node adds each update to
the notes, and a model writes the current position from ALL the notes.

    no checkpointer   the model only ever sees the latest update
    MemorySaver       remembers while this program runs
    SqliteSaver       written to a file, survives a restart

It is the same checkpointer as the memory mission. There it held a conversation,
here it holds the progress of a workflow.

Run:  uv run 06_checkpointing.py      (then run it a second time)
"""

import operator
import os
import sqlite3
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from graph_view import show
from models import get_model, which_provider

if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 6 - A WORKFLOW THAT REMEMBERS")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=150)
DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workflow_state.sqlite")


class ClaimState(TypedDict):
    update: str
    notes: Annotated[list, operator.add]
    position: str


def record(state):
    return {"notes": [state["update"]]}


def summarise(state):
    answer = model.invoke("Using only these claim notes, state in one sentence where the claim stands "
                          "and what is still missing.\n\n" + "\n".join(state["notes"]))
    return {"position": answer.content.strip()}


def build(checkpointer):
    """The same graph every time. Only the checkpointer changes."""
    builder = StateGraph(ClaimState)
    builder.add_node("record", record)
    builder.add_node("summarise", summarise)
    builder.add_edge(START, "record")
    builder.add_edge("record", "summarise")
    builder.add_edge("summarise", END)
    return builder.compile(checkpointer=checkpointer)


def send(graph, update, config=None):
    result = graph.invoke({"update": update, "notes": [], "position": ""}, config)
    print("   update  :", update)
    print("   notes   :", len(result["notes"]))
    print("   position:", result["position"])
    print("")


show(build(None), "The graph", image_name="06_checkpointing.png")

first = "Claim 77 opened: car damaged in an accident."
second = "Photos received. Repair estimate still awaited."

print("1. NO CHECKPOINTER - the second call has forgotten the first")
plain = build(None)
send(plain, first)
send(plain, second)

print("2. MemorySaver - same thread_id, so the notes build up")
remembering = build(MemorySaver())
config = {"configurable": {"thread_id": "claim-77"}}
send(remembering, first, config)
send(remembering, second, config)

print("3. SqliteSaver - written to a file")
# check_same_thread=False because the graph may run steps on different threads.
connection = sqlite3.connect(DB_FILE, check_same_thread=False)
durable = build(SqliteSaver(connection))
durable_config = {"configurable": {"thread_id": "claim-77"}}

saved = durable.get_state(durable_config).values.get("notes", [])
if len(saved) == 0:
    print("   Nothing saved yet. This is the first run.")
    send(durable, first, durable_config)
else:
    print("   Found " + str(len(saved)) + " note(s) saved by an earlier run.")
    send(durable, "Repair estimate received: Rs 42,000.", durable_config)

print("Run this file AGAIN. Only section 3 remembers. Delete workflow_state.sqlite to start again.")
