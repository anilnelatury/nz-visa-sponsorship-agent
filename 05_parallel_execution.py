"""
05 - Running Steps At the Same Time

If two steps do not need each other's output, they can run together.

Point several edges out of one node and LangGraph runs those nodes at once. Point
their edges into one node and it waits for all of them. No threading code.

Here three model calls each look at a loan application from a different angle.

One rule: if parallel nodes write to the SAME field, that field must be
Annotated with operator.add, or they clash.

Run:  uv run 05_parallel_execution.py
"""

import operator
import time
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

from graph_view import show
from models import get_model, which_provider

if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 5 - RUNNING STEPS AT THE SAME TIME")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=120)


class LoanState(TypedDict):
    application: str
    findings: Annotated[list, operator.add]     # three nodes write here, so it must ADD
    seconds: Annotated[list, operator.add]      # how long each model call took
    decision: str


def ask(angle, application):
    """One model call, looking at the application from one angle."""
    print("  [" + angle + "] starting")
    started = time.time()
    answer = model.invoke("In one short sentence, assess only the " + angle + " of this loan application:\n\n"
                          + application)
    print("  [" + angle + "] done")
    return {"findings": [angle + ": " + answer.content.strip()], "seconds": [time.time() - started]}


def check_income(state):
    return ask("income", state["application"])


def check_debt(state):
    return ask("existing debt", state["application"])


def check_fraud(state):
    return ask("fraud risk", state["application"])


def decide(state):
    print("  [decide] all three are in, calling the model")
    answer = model.invoke("Based on these findings, reply APPROVE or REFER with a short reason.\n\n"
                          + "\n".join(state["findings"]))
    return {"decision": answer.content.strip()}


builder = StateGraph(LoanState)
builder.add_node("income", check_income)
builder.add_node("debt", check_debt)
builder.add_node("fraud", check_fraud)
builder.add_node("decide", decide)

# Three edges out of START: they run together.
builder.add_edge(START, "income")
builder.add_edge(START, "debt")
builder.add_edge(START, "fraud")

# Three edges into decide: it waits for all of them.
builder.add_edge("income", "decide")
builder.add_edge("debt", "decide")
builder.add_edge("fraud", "decide")
builder.add_edge("decide", END)
graph = builder.compile()

show(graph, "Three checks fan out, then join at decide", image_name="05_parallel_execution.png")

started = time.time()
result = graph.invoke({
    "application": "Salaried, Rs 90,000 a month, 6 years with one employer, car loan EMI Rs 15,000, "
                   "asking for Rs 8 lakh for home repairs.",
    "findings": [], "seconds": [], "decision": "",
})
took = time.time() - started

print("")
for finding in result["findings"]:
    print("  - " + finding)
print("")
print("Decision:", result["decision"])
print("")
print("The three checks added together took " + str(round(sum(result["seconds"]), 1)) + " seconds of model time.")
print("The whole graph, including the decision, took " + str(round(took, 1)) + " seconds.")
print("")
print("TRY NEXT: change findings to a plain 'list' and run again. The nodes will clash.")
