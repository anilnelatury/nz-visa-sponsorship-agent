"""
07 - Stopping to Ask a Person

Some steps should not happen without a person saying yes.

    interrupt(...)          inside a node. The graph stops here and shows the value
                            you pass to whoever must decide.
    Command(resume=answer)  how you continue. The answer becomes the return value
                            of that interrupt() call.

A checkpointer is required, because the state must be saved while everyone waits.

The model reads the customer's message, finds the amount and recommends. A rule in
plain Python decides whether a person is needed. The model never approves money.

Run:  uv run 07_human_approval.py
"""

from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from graph_view import show
from models import get_model, which_provider

if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 7 - PAUSING FOR A PERSON")
print("Running on:", which_provider())
print("====================================================================")

AUTO_LIMIT = 5000
model = get_model(temperature=0.0, max_tokens=200)


class Assessment(BaseModel):
    amount: int = Field(description="the refund amount asked for, as a whole number")
    advice: str = Field(description="one short sentence advising the approver")


assessor = model.with_structured_output(Assessment)


class RefundState(TypedDict):
    request: str
    amount: int
    advice: str
    decision: str
    outcome: str


def assess(state):
    print("  [assess] calling the model")
    result = assessor.invoke("Read this refund request.\n\n" + state["request"])
    return {"amount": result.amount, "advice": result.advice}


def route(state):
    # A business rule, not a model decision.
    if state["amount"] > AUTO_LIMIT:
        return "ask_human"
    return "pay"


def ask_human(state):
    """Execution STOPS on the interrupt line and waits."""
    answer = interrupt({"amount": state["amount"], "advice": state["advice"]})
    return {"decision": answer}


def after_human(state):
    if state["decision"] == "approve":
        return "pay"
    return "reject"


def pay(state):
    return {"outcome": "Refund of " + str(state["amount"]) + " paid."}


def reject(state):
    return {"outcome": "Refund refused."}


builder = StateGraph(RefundState)
builder.add_node("assess", assess)
builder.add_node("ask_human", ask_human)
builder.add_node("pay", pay)
builder.add_node("reject", reject)
builder.add_edge(START, "assess")
builder.add_conditional_edges("assess", route, {"ask_human": "ask_human", "pay": "pay"})
builder.add_conditional_edges("ask_human", after_human, {"pay": "pay", "reject": "reject"})
builder.add_edge("pay", END)
builder.add_edge("reject", END)
graph = builder.compile(checkpointer=MemorySaver())

show(graph, "The graph. ask_human is where it pauses", image_name="07_human_approval.png")


def run_refund(request, thread):
    print("--------------------------------------------------------------------")
    print("Request:", request)
    config = {"configurable": {"thread_id": thread}}
    result = graph.invoke({"request": request, "amount": 0, "advice": "", "decision": "", "outcome": ""}, config)

    # If the graph paused, the result carries an __interrupt__ entry.
    if "__interrupt__" in result:
        waiting = result["__interrupt__"][0].value
        print("")
        print("  PAUSED. Amount:", waiting["amount"])
        print("  Model's advice:", waiting["advice"])
        answer = ""
        while answer not in ["approve", "reject"]:
            answer = input("  Type approve or reject: ").strip().lower()
        # Continue from exactly where it stopped.
        result = graph.invoke(Command(resume=answer), config)

    print("  Outcome:", result["outcome"])
    print("")


run_refund("I am Asha. I was charged Rs 1200 twice, please refund the extra one.", "refund-small")
run_refund("I am Ravi. Rs 45000 was taken from my card for an order I cancelled.", "refund-large")

print("The first never stopped. The second waited for you, then carried on from the same place.")
print("TRY NEXT: change AUTO_LIMIT to 100, so the small refund asks too.")
