"""
03 - AI Routing: The Model Chooses the Path

Everything so far ran in a straight line. Real work branches: a billing question goes
one way, a technical fault another, and anything else goes to a person.

Here the MODEL makes that choice. This is AI-based routing.

    classify       the model reads the message and picks a route, with a reason
    choose_route   a plain function that reads that choice from the state
    the mapping    which choice leads to which node

The model is forced to answer with one of three words (see Route below), so it
cannot invent a path that does not exist.

Run:  uv run 03_conditional_routing.py
"""

import os

from dotenv import load_dotenv
from typing import Literal
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

from graph_view import show
from models import get_model, which_provider

load_dotenv()
if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 3 - AI CHOOSES THE PATH")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=200)


# The model must fill in this form. Literal means: only these three words are allowed.
class Route(BaseModel):
    category: Literal["billing", "technical", "other"] = Field(description="which team should handle this")
    reason: str = Field(description="one short sentence saying why")


router = model.with_structured_output(Route)


class SupportState(TypedDict):
    message: str
    category: str
    reason: str
    answer: str


def classify(state):
    """AI ROUTING: the model decides which road this message takes."""
    choice = router.invoke("Which team should handle this customer message?\n\n" + state["message"])
    print("  [classify] model chose:", choice.category, "-", choice.reason)
    return {"category": choice.category, "reason": choice.reason}


def handle_billing(state):
    print("  [billing] handling")
    reply = model.invoke("Answer this billing question in two sentences.\n\n" + state["message"])
    return {"answer": reply.content.strip()}


def handle_technical(state):
    print("  [technical] handling")
    reply = model.invoke("Answer this technical problem in two sentences.\n\n" + state["message"])
    return {"answer": reply.content.strip()}


def handle_other(state):
    print("  [other] handing to a human")
    return {"answer": "Passed to a human agent. Nobody automated this path."}


# The model has already decided, in classify. This function only reads that decision
# and returns the name of the road.
def choose_route(state):
    return state["category"]


builder = StateGraph(SupportState)
builder.add_node("classify", classify)
builder.add_node("billing", handle_billing)
builder.add_node("technical", handle_technical)
builder.add_node("other", handle_other)

builder.add_edge(START, "classify")

# add_conditional_edges is the branch. After classify runs, call choose_route,
# then follow the mapping from whatever name it returned.
builder.add_conditional_edges(
    "classify",
    choose_route,
    {
        "billing": "billing",
        "technical": "technical",
        "other": "other",
    },
)

builder.add_edge("billing", END)
builder.add_edge("technical", END)
builder.add_edge("other", END)

graph = builder.compile()

show(graph, "The graph, with three roads out of classify", image_name="03_conditional_routing.png")


def run(message):
    print("--------------------------------------------------------------------")
    print("Message:", message)
    result = graph.invoke({"message": message, "category": "", "reason": "", "answer": ""})
    print("  Route taken:", result["category"])
    print("  Answer:", result["answer"])
    print("")


run("I was charged twice for my subscription this month.")
run("The mobile app crashes every time I open the reports page.")
run("Do you have an office in Hyderabad?")

print("====================================================================")
print("Same graph, three different paths. The model picked each one.")
print("")
print("Type your own messages and watch which road they take.")
print("Type 'exit' to quit.")
print("====================================================================")

while True:
    typed = input("\nYou: ").strip()
    if typed == "":
        continue
    if typed.lower() == "exit" or typed.lower() == "quit":
        print("Bye.")
        break
    run(typed)
