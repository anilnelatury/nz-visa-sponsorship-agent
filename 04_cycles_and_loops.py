"""
04 - Cycles: Sending Work Back to Be Redone

An edge can point BACKWARDS. That is the second thing a graph gives you that
a straight pipeline cannot: the work can be sent back and tried again.

The pattern here is the one you will reuse most:

    write  ->  review  ->  good enough?  ->  yes: stop
                              |
                              no: back to write

Two details make it safe:

    The reviewer returns a SCORE and a REASON, not a paragraph. We use a
    Pydantic model so the answer is always the same shape and the router can
    read it. Asking a model for prose and then parsing it is how loops break.

    There is a maximum number of attempts. Without one, a strict reviewer and
    a weak writer will loop until your budget is gone.

RUN:
    uv run 04_cycles_and_loops.py
"""

import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Annotated
import operator
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

from graph_view import show
from models import get_model, which_provider

load_dotenv()
if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 4 - A LOOP THAT STOPS")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.3, max_tokens=300)

MAX_ATTEMPTS = 3


# The reviewer must answer in this shape. Not a paragraph, a filled-in form.
class Review(BaseModel):
    score: int = Field(description="quality from 1 to 10")
    reason: str = Field(description="one short sentence saying what is weak")


reviewer = model.with_structured_output(Review)


class DraftState(TypedDict):
    brief: str
    draft: str
    score: int
    reason: str
    pass_mark: int
    attempts: Annotated[int, operator.add]


def write(state):
    attempt = state["attempts"] + 1
    print("  [write] attempt", attempt)
    instruction = "Write a two sentence customer apology for this situation:\n\n" + state["brief"]
    if state["reason"] != "":
        instruction = instruction + "\n\nYour last attempt was rejected because: " + state["reason"]
        instruction = instruction + "\nFix exactly that."
    reply = model.invoke(instruction)
    return {"draft": reply.content.strip(), "attempts": 1}


def review(state):
    result = reviewer.invoke(
        "Score this customer apology from 1 to 10 and say in one sentence what is weak.\n\n"
        + state["draft"]
    )
    print("  [review] score", result.score, "-", result.reason)
    return {"score": result.score, "reason": result.reason}


# The router reads the score and the attempt count, then picks a road.
def good_enough(state):
    if state["score"] >= state["pass_mark"]:
        return "done"
    if state["attempts"] >= MAX_ATTEMPTS:
        print("  [router] out of attempts, stopping anyway")
        return "done"
    print("  [router] not good enough, sending it back")
    return "retry"


builder = StateGraph(DraftState)
builder.add_node("write", write)
builder.add_node("review", review)
builder.add_edge(START, "write")
builder.add_edge("write", "review")

# The backwards edge lives here: "retry" points at write, a node we already ran.
builder.add_conditional_edges("review", good_enough, {"retry": "write", "done": END})

graph = builder.compile()

show(graph, "The graph, with an edge pointing back to write", image_name="04_cycles_and_loops.png")

brief = "A customer's order was delivered two weeks late and arrived damaged."


def run(pass_mark, label):
    print("--------------------------------------------------------------------")
    print(label + "  (pass mark " + str(pass_mark) + ", limit " + str(MAX_ATTEMPTS) + " attempts)")
    print("")
    result = graph.invoke({
        "brief": brief, "draft": "", "score": 0,
        "reason": "", "pass_mark": pass_mark, "attempts": 0,
    })
    print("")
    print("  Stopped after " + str(result["attempts"]) + " attempt(s), final score "
          + str(result["score"]))
    print("")


# A reachable bar. The loop exits because the work was good enough.
run(7, "CASE 1 - a fair reviewer")

# A bar almost nothing clears. The loop exits because it ran out of attempts.
run(10, "CASE 2 - an impossible reviewer")

print("====================================================================")
print("Two exits from the same loop:")
print("  Case 1 stopped because the work passed.")
print("  Case 2 stopped because it hit the attempt limit.")
print("")
print("Case 2 is the one people forget to build. Without that limit, a strict")
print("reviewer and a weak writer will loop until your budget is gone.")
print("")
print("TRY NEXT: change MAX_ATTEMPTS to 1. Case 1 still passes, and case 2")
print("gives up immediately. The limit is your only guarantee of stopping.")
