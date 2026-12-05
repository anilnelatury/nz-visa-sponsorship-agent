"""
01 - Nodes and Edges, with a model inside

A graph is two things and nothing more:

    NODES - the steps. Each one is an ordinary Python function.
    EDGES - the arrows. They say which step runs after which.

A node can be plain Python, or it can call a language model. The graph treats both
the same way. Here one node of the three calls a model.

Run:  uv run 01_nodes_and_edges.py
"""

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

from graph_view import show
from models import get_model, which_provider

if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 1 - NODES AND EDGES")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=150)


# The state is what travels between the nodes.
class State(TypedDict):
    message: str
    reply: str
    tone: str


# NODE 1: plain Python. It takes the state and returns only what it changes.
def tidy_up(state):
    print("  [tidy_up]  plain Python")
    return {"message": state["message"].strip()}


# NODE 2: a model call. Same shape as any other node.
def draft_reply(state):
    print("  [draft]    calling the model")
    answer = model.invoke("Write a one sentence reply to this customer message:\n\n" + state["message"])
    return {"reply": answer.content.strip()}

# NODE 3: a model call. Same shape as any other node.
def judge_tone(state):
    print("  [judge_tone]    calling the model")
    answer = model.invoke("Judge the customer tone. Reply only with 'Angry','Calm'or'Worried' :\n\n" + state["message"])
    return {"reply": answer.content.strip()}


# NODE 4: plain Python again.
def sign_off(state):
    print("  [sign_off] plain Python")
    return {"reply": state["reply"] + " - SecureBank Support"}


# Build the graph: add the nodes, then draw the arrows between them.
builder = StateGraph(State)
builder.add_node("tidy_up", tidy_up)
builder.add_node("draft_reply", draft_reply)
builder.add_node("judge_tone", judge_tone)
builder.add_node("sign_off", sign_off)

builder.add_edge(START, "tidy_up")
builder.add_edge("tidy_up", "draft_reply")
builder.add_edge("draft_reply", "sign_off")
builder.add_edge("draft_reply", "judge_tone")
builder.add_edge("sign_off", END)

# compile() turns the description into something you can run.
graph = builder.compile()

show(graph, "The graph you just built", image_name="01_nodes_and_edges.png")

result = graph.invoke({"message": "   My debit card was declined at a shop today.   ", "reply": ""})

print("")
print("Message:", result["message"])
print("Reply  :", result["reply"])
print("")
print("TRY NEXT: add a node between tidy_up and draft_reply that asks the model whether")
print("the customer sounds angry, worried or calm.")
