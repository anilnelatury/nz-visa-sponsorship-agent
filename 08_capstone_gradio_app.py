"""
08 - Capstone: The Dispute Desk

Everything from this mission in one graph, behind a screen a colleague could use.

    AI routing      the model reads the dispute, classifies it and finds the amount
    parallel        three checks run at the same time
    a loop          a weak reply letter is sent back to be rewritten
    human approval  anything above the limit waits for a person to press a button
    checkpointing   the state is held while it waits

The payment, history and risk checks are stand-ins: each waits a second and returns
fixed text. In a real system they would call your own services.

Run:  uv run 08_capstone_gradio_app.py
      Then open the http://127.0.0.1:7872 link it prints.
"""

import operator
import os
import socket
import time
from typing import Annotated

import gradio as gr
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from graph_view import IMAGE_FOLDER
from models import get_model, which_provider

load_dotenv()
if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

model = get_model(temperature=0.0, max_tokens=350)

AUTO_LIMIT = 5000
PASS_MARK = 7
MAX_REWRITES = 2


class Triage(BaseModel):
    category: str = Field(description="one of: duplicate, fraud, service")
    amount: int = Field(description="the disputed amount as a whole number")


class LetterReview(BaseModel):
    score: int = Field(description="quality from 1 to 10")
    reason: str = Field(description="one short sentence on what is weak")


triager = model.with_structured_output(Triage)
reviewer = model.with_structured_output(LetterReview)


class DisputeState(TypedDict):
    complaint: str
    category: str
    amount: int
    checks: Annotated[list, operator.add]
    trace: Annotated[list, operator.add]
    letter: str
    score: int
    reason: str
    rewrites: Annotated[int, operator.add]
    decision: str
    outcome: str


# ------------------------------------------------------------------- nodes
# Each node returns what it changed. The trace field lets the screen show what the graph did.

def triage(state):
    result = triager.invoke(
        "Read this billing dispute. Classify it as duplicate, fraud or service, "
        "and extract the disputed amount as a number.\n\n" + state["complaint"]
    )
    return {"category": result.category, "amount": result.amount,
            "trace": ["triage: " + result.category + ", amount " + str(result.amount)]}


def check_payments(state):
    time.sleep(1)
    return {"checks": ["payment record found"], "trace": ["payments checked"]}


def check_history(state):
    time.sleep(1)
    return {"checks": ["no similar dispute in 12 months"], "trace": ["history checked"]}


def check_risk(state):
    time.sleep(1)
    return {"checks": ["risk score low"], "trace": ["risk checked"]}


def write_letter(state):
    instruction = (
        "Write a two sentence reply to a customer about their billing dispute.\n"
        "All amounts are in rupees.\n"
        "Category: " + state["category"] + "\n"
        "Amount: " + str(state["amount"]) + "\n"
        "Complaint: " + state["complaint"]
    )
    if state["reason"] != "":
        instruction = instruction + "\n\nThe last draft was rejected: " + state["reason"]
    reply = model.invoke(instruction)
    return {"letter": reply.content.strip(), "rewrites": 1, "trace": ["letter drafted"]}


def review_letter(state):
    result = reviewer.invoke("Score this customer reply from 1 to 10.\n\n" + state["letter"])
    return {"score": result.score, "reason": result.reason,
            "trace": ["letter reviewed, score " + str(result.score)]}


def letter_good(state):
    if state["score"] >= PASS_MARK:
        return "ready"
    if state["rewrites"] >= MAX_REWRITES:
        return "ready"
    return "rewrite"


def check_amount(state):
    return {}


def needs_person(state):
    if state["amount"] > AUTO_LIMIT:
        return "ask_human"
    return "settle"


def ask_human(state):
    answer = interrupt({
        "question": "Approve this refund?",
        "category": state["category"],
        "amount": state["amount"],
        "letter": state["letter"],
    })
    return {"decision": answer, "trace": ["a person said " + str(answer)]}


def after_human(state):
    if state["decision"] == "approve":
        return "settle"
    return "reject"


def settle(state):
    return {"outcome": "Settled. " + str(state["amount"]) + " refunded.",
            "trace": ["settled"]}


def reject(state):
    return {"outcome": "Rejected after review. Nothing refunded.",
            "trace": ["rejected"]}


builder = StateGraph(DisputeState)
builder.add_node("triage", triage)
builder.add_node("payments", check_payments)
builder.add_node("history", check_history)
builder.add_node("risk", check_risk)
builder.add_node("write", write_letter)
builder.add_node("review", review_letter)
builder.add_node("check_amount", check_amount)
builder.add_node("ask_human", ask_human)
builder.add_node("settle", settle)
builder.add_node("reject", reject)

builder.add_edge(START, "triage")
builder.add_edge("triage", "payments")
builder.add_edge("triage", "history")
builder.add_edge("triage", "risk")
builder.add_edge("payments", "write")
builder.add_edge("history", "write")
builder.add_edge("risk", "write")
builder.add_edge("write", "review")
builder.add_conditional_edges("review", letter_good,
                              {"rewrite": "write", "ready": "check_amount"})
builder.add_conditional_edges("check_amount", needs_person,
                              {"ask_human": "ask_human", "settle": "settle"})
builder.add_conditional_edges("ask_human", after_human,
                              {"settle": "settle", "reject": "reject"})
builder.add_edge("settle", END)
builder.add_edge("reject", END)

graph = builder.compile(checkpointer=MemorySaver())

# Draw the workflow once, at startup, so the screen can show it.
PICTURE = os.path.join(IMAGE_FOLDER, "08_capstone_app.png")
try:
    handle = open(PICTURE, "wb")
    handle.write(graph.get_graph().draw_mermaid_png())
    handle.close()
except Exception:
    PICTURE = None


def format_trace(steps):
    text = ""
    for step in steps:
        text = text + "- " + step + "\n"
    return text


def submit(complaint, case_number):
    """
    Start a case. The graph either finishes, or stops at the approval node.

    Returns: status, trace, letter, approval panel visibility, thread id,
             next case number
    """
    if complaint.strip() == "":
        return "Type a dispute first.", "", "", gr.update(visible=False), "", case_number

    thread = "case-" + str(case_number)
    config = {"configurable": {"thread_id": thread}}
    start = {"complaint": complaint, "category": "", "amount": 0, "checks": [],
             "trace": [], "letter": "", "score": 0, "reason": "", "rewrites": 0,
             "decision": "", "outcome": ""}

    result = graph.invoke(start, config)

    # PAUSED. The graph is holding its place until a person decides.
    if "__interrupt__" in result:
        request = result["__interrupt__"][0].value
        status = ("**Waiting for approval**\n\n"
                  "Category: " + request["category"] + "  \n"
                  "Amount: " + str(request["amount"]) + " (above the "
                  + str(AUTO_LIMIT) + " limit)")
        return (status, format_trace(result["trace"]), request["letter"],
                gr.update(visible=True), thread, case_number + 1)

    # Finished on its own.
    status = "**Done, with no human needed**\n\n" + result["outcome"]
    return (status, format_trace(result["trace"]), result["letter"],
            gr.update(visible=False), "", case_number + 1)


def decide(answer, thread):
    """Resume the paused graph, carrying the person's decision into it."""
    if thread == "":
        return "Nothing is waiting.", "", gr.update(visible=False)

    config = {"configurable": {"thread_id": thread}}
    result = graph.invoke(Command(resume=answer), config)

    status = "**Done, after a person decided**\n\n" + result["outcome"]
    return status, format_trace(result["trace"]), gr.update(visible=False)


with gr.Blocks(title="The Dispute Desk") as demo:
    gr.Markdown(
        "# The Dispute Desk\n"
        "One LangGraph workflow behind a screen. Small refunds settle "
        "themselves. Large ones wait for you.\n\n"
        "Running on: **" + which_provider() + "**"
    )

    with gr.Accordion("How to use this", open=True):
        gr.Markdown(
            "1. Send the small dispute first. It runs the whole way through "
            "and never asks you anything.\n"
            "2. Send the large one. It stops, shows you the draft letter, and "
            "waits. Press **Approve** or **Reject**.\n"
            "3. Watch the steps list. The three checks run at the same time.\n"
            "4. The picture on the left is the graph doing all of this. Every "
            "case travels through it.\n\n"
            "The graph did not start again when you pressed the button. It "
            "carried on from where it stopped."
        )

    with gr.Row():
        with gr.Column(scale=1):
            if PICTURE is not None:
                gr.Image(value=PICTURE, label="The workflow", show_label=True,
                         interactive=False, height=430)
            else:
                gr.Markdown("(The workflow picture needs internet to draw.)")

        with gr.Column(scale=1):
            complaint = gr.Textbox(
                label="The dispute",
                placeholder="I was charged 1200 twice for the same order.",
                lines=3,
            )
            gr.Examples(
                examples=[
                    "I was charged 1200 twice for the same order last Tuesday.",
                    "Someone used my card for 45000 of purchases I never made.",
                    "My subscription renewed at 8000 but I cancelled it last month.",
                ],
                inputs=complaint,
            )
            send = gr.Button("Send to the desk", variant="primary")
            status = gr.Markdown("Nothing running yet.")

            with gr.Group(visible=False) as approval:
                gr.Markdown("### This one needs you")
                letter = gr.Textbox(label="Draft letter to the customer", lines=4)
                with gr.Row():
                    approve_button = gr.Button("Approve", variant="primary")
                    reject_button = gr.Button("Reject")

            trace = gr.Markdown(label="What the graph did")

    thread_box = gr.State("")
    counter = gr.State(1)

    send.click(submit, [complaint, counter],
               [status, trace, letter, approval, thread_box, counter])
    approve_button.click(lambda t: decide("approve", t), [thread_box],
                         [status, trace, approval])
    reject_button.click(lambda t: decide("reject", t), [thread_box],
                        [status, trace, approval])


def pick_port(preferred):
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    busy = probe.connect_ex(("127.0.0.1", preferred))
    probe.close()
    if busy != 0:
        return preferred
    return 0


port = pick_port(7872)
print("Opening http://127.0.0.1:" + str(port))
print("Press Ctrl+C in this terminal to stop.")
demo.launch(server_name="127.0.0.1", server_port=port, inbrowser=True)
