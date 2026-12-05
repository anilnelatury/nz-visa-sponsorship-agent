"""
02 - State: What Travels Between the Nodes

Fields in the state behave in one of two ways:

    REPLACE - the new value wins. This is the default.
    ADD     - the new value is added to what is already there.

A status should be replaced. A history of steps should be added to, or each node
would wipe the one before it. You choose per field, in the state itself.

Two Python terms used here:
    TypedDict                      a dictionary with a fixed list of fields and types
    Annotated[list, operator.add]  "this field is a list, and new values are ADDED to it"

Run:  uv run 02_state.py
"""

import operator
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

from graph_view import show
from models import get_model, which_provider

if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 2 - STATE, AND HOW FIELDS COMBINE")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=120)


class TicketState(TypedDict):
    ticket: str
    status: str                                 # replaced
    summary: str                                # replaced
    priority: str                               # replaced
    steps: Annotated[list, operator.add]        # ADDED to, never replaced


def receive(state):
    print("  [receive]    got the ticket")
    return {"status": "received", "steps": ["received the ticket"]}


def summarise(state):
    print("  [summarise]  calling the model")
    answer = model.invoke("Summarise this ticket in under ten words:\n\n" + state["ticket"])
    return {"summary": answer.content.strip(), "status": "summarised", "steps": ["model wrote a summary"]}


def set_priority(state):
    print("  [priority]   calling the model")
    answer = model.invoke("Reply with ONE word, high, medium or low. How urgent is this?\n\n" + state["summary"])
    return {"priority": answer.content.strip(), "status": "prioritised", "steps": ["model set the priority"]}


builder = StateGraph(TicketState)
builder.add_node("receive", receive)
builder.add_node("summarise", summarise)
builder.add_node("set_priority", set_priority)
builder.add_edge(START, "receive")
builder.add_edge("receive", "summarise")
builder.add_edge("summarise", "set_priority")
builder.add_edge("set_priority", END)
graph = builder.compile()

show(graph, "The graph", image_name="02_state.png")

result = graph.invoke({
    "ticket": "I was charged twice for one order and my rent is due tomorrow.",
    "status": "new", "summary": "", "priority": "", "steps": [],
})

print("")
print("Summary :", result["summary"])
print("Priority:", result["priority"])
print("")
print("status  (replaced): " + result["status"] + "   <- only the last value survived")
print("steps   (added to): every node's entry is still here")
for step in result["steps"]:
    print("        - " + step)
print("")
print("TRY NEXT: change 'steps: Annotated[list, operator.add]' to 'steps: list' and run")
print("again. Only the last node's entry survives.")
