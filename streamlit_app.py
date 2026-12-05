"""
streamlit_app.py — New Zealand Jobs & Visa Sponsorship AI Agent Chatbot.

Powered by LangGraph (AI routing, parallel specialist checks, self-review loop,
human-in-the-loop interrupt/resume, and MemorySaver checkpointing) and Streamlit.
"""

from __future__ import annotations

import os
import time
import uuid

import streamlit as st
from langgraph.types import Command


def _sync_secrets_to_env() -> None:
    """Load Streamlit Cloud secrets into os.environ when available."""
    try:
        for key in (
            "GROQ_API_KEY",
            "DEEPSEEK_API_KEY",
            "SERPER_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
        ):
            val = st.secrets.get(key, "")
            if isinstance(val, str) and val.strip():
                os.environ[key] = val.strip()
    except Exception:
        # Local runs without .streamlit/secrets.toml fall back to .env
        pass


_sync_secrets_to_env()

from nz_visa_graph import (  # noqa: E402
    build_nz_visa_graph,
    live_search_provider,
    make_initial_state,
    provider_status,
)

# Re-apply secrets in case models.py's load_dotenv ran on import with an empty .env
_sync_secrets_to_env()

st.set_page_config(
    page_title="NZ Visa Sponsorship Advisor",
    page_icon=":material/flight_takeoff:",
    layout="wide",
)

NODE_LABELS: dict[str, str] = {
    "intake_router": "Classifying intent & extracting profile",
    "fast_qa": "Answering NZ visa question",
    "check_green_list": "Checking Green List Tier 1 / Tier 2 & ANZSCO",
    "check_wage_threshold": "Checking NZD median wage & thresholds",
    "check_employer_market": "Checking Accredited Employer & regional demand",
    "check_live_inz_policy": "Fetching live NZ immigration updates (Web Search)",
    "draft_advisory": "Drafting tailored NZ visa advisory",
    "review_advisory": "Self-reviewing accuracy & completeness",
    "gate_check": "Checking human-approval gate",
    "human_review": "Waiting for your approval",
    "finalize_response": "Finalizing response & follow-ups",
}

SUGGESTIONS: dict[str, str] = {
    ":blue[:material/verified_user:] Software Engineer Green List check": (
        "I am a Senior Software Engineer with 6 years experience offered NZD $135,000 in Auckland. "
        "Do I qualify for Green List visa sponsorship?"
    ),
    ":green[:material/work:] Find visa-sponsored roles in Wellington": (
        "How should a Civil Engineer with 4 years experience target INZ Accredited Employers in Wellington?"
    ),
    ":orange[:material/edit_note:] Draft a sponsorship pitch": (
        "Draft a visa sponsorship cover letter for a Cloud DevOps Engineer applying to an Auckland SaaS company."
    ),
    ":violet[:material/help:] Explain AEWV vs Green List": (
        "What is the difference between an Accredited Employer Work Visa (AEWV) and Green List Straight to Residence?"
    ),
}


@st.cache_resource
def get_graph():
    return build_nz_visa_graph()


def _init_state() -> None:
    st.session_state.setdefault("chats", {})
    st.session_state.setdefault("chat_titles", {})
    st.session_state.setdefault("pending_interrupts", {})
    if "chat_id" not in st.session_state:
        cid = uuid.uuid4().hex
        st.session_state.chat_id = cid
        st.session_state.chats[cid] = []


def _open_chat(chat_id: str) -> None:
    st.session_state.chat_id = chat_id


def _new_chat() -> None:
    chats = st.session_state.chats
    current = st.session_state.chat_id
    if chats.get(current):
        cid = uuid.uuid4().hex
        st.session_state.chat_id = cid
        chats[cid] = []


def _chat_context_summary(messages: list[dict], limit: int = 4) -> str:
    recent = messages[-limit:]
    lines = []
    for m in recent:
        role = "User" if m["role"] == "user" else "Advisor"
        lines.append(f"{role}: {m['content'][:300]}")
    return "\n".join(lines)


def _run_graph_stream(graph, payload, config: dict) -> tuple[list[dict], int, dict | None, dict]:
    """Stream LangGraph node updates into a compact thinking container."""
    steps: list[dict] = []
    t0 = time.time()

    with st.status(":shimmer[Running NZ Visa LangGraph pipeline...]", type="compact") as thinking:
        for update in graph.stream(payload, config, stream_mode="updates"):
            for node_name, node_data in update.items():
                if node_name == "__interrupt__":
                    continue
                label = NODE_LABELS.get(node_name, node_name)
                detail_lines = []
                if isinstance(node_data, dict):
                    for tr in node_data.get("trace", []):
                        detail_lines.append(f"- {tr}")
                    for chk in node_data.get("checks", []):
                        detail_lines.append(f"> {chk}")
                detail = "\n".join(detail_lines) if detail_lines else "Completed."

                step_box = thinking.status(label, type="step", state="complete")
                step_box.markdown(detail)
                steps.append({"label": label, "detail": detail})

        elapsed = max(1, round(time.time() - t0))
        snapshot = graph.get_state(config)
        interrupt_payload = None
        if snapshot.tasks:
            for task in snapshot.tasks:
                if getattr(task, "interrupts", None):
                    interrupt_payload = task.interrupts[0].value
                    break

        if interrupt_payload is not None:
            thinking.update(label=f"Paused for review ({elapsed}s)", state="complete")
        else:
            thinking.update(label=f"Thought for {elapsed}s", state="complete")

    return steps, elapsed, interrupt_payload, dict(snapshot.values)


_init_state()
graph = get_graph()
provider = provider_status()

chats: dict[str, list[dict]] = st.session_state.chats
open_id: str = st.session_state.chat_id
messages: list[dict] = chats.setdefault(open_id, [])
thread_config = {"configurable": {"thread_id": f"nz-visa-{open_id}"}}

# ------------------------------------------------------------------- Sidebar
with st.sidebar:
    st.markdown("### NZ Visa Agent")
    st.caption("New Zealand jobs & visa sponsorship advisor")

    if provider == "none":
        st.badge("No API key", icon=":material/warning:", color="red")
    else:
        st.badge(f"Model: {provider}", icon=":material/bolt:", color="green")

    search_src = live_search_provider()
    if search_src != "none":
        st.badge(f"Live data: {search_src} Search", icon=":material/travel_explore:", color="blue")
    else:
        st.badge("Live data: Off (built-in)", icon=":material/database:", color="gray")

    st.button(
        "New chat",
        icon=":material/edit_square:",
        width="stretch",
        on_click=_new_chat,
    )

    arch_expander = st.expander("LangGraph architecture", on_change="rerun")
    if arch_expander.open:
        with arch_expander:
            st.markdown(
                "- **Intake router**: Structured intent & NZD salary extraction\n"
                "- **Parallel checks**: Green List, Wage Threshold, Accredited Employers\n"
                "- **Self-review loop**: Quality grading & auto-rewrite\n"
                "- **Human-in-the-loop**: Approval gate via `interrupt()` & `MemorySaver`"
            )
            with st.popover("View Mermaid diagram"):
                st.code(graph.get_graph().draw_mermaid(), language="mermaid")

    st.divider()
    st.caption("Recent conversations")
    with st.container(gap=None):
        has_recent = False
        for cid, chat_msgs in reversed(list(chats.items())):
            if not chat_msgs:
                continue
            has_recent = True
            title = st.session_state.chat_titles.get(cid) or chat_msgs[0]["content"][:44]
            st.button(
                f"**{title}**" if cid == open_id else title,
                type="tertiary",
                wrap=False,
                key=f"chat_{cid}",
                on_click=_open_chat,
                args=(cid,),
            )
        if not has_recent:
            st.caption("No conversations yet.")

# ------------------------------------------------------------------- Main Header
st.title("New Zealand Visa Sponsorship Advisor")
st.caption(
    "LangGraph multi-step agent for AEWV, Green List Tier 1 & 2, salary benchmarks, "
    "and accredited employer pitches. Always verify live rules at immigration.govt.nz."
)

if provider == "none":
    st.error(
        "No LLM API key detected. Add `GROQ_API_KEY` or `DEEPSEEK_API_KEY` to "
        "`.env` locally or to Streamlit Cloud **App Settings -> Secrets**.",
        icon=":material/key_off:",
        title="API key required",
    )
    st.stop()

# ------------------------------------------------------------------- Render History
for msg in messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and (steps := msg.get("steps")):
            sec = msg.get("seconds", 1)
            label = f"Thought for {sec} second{'s' if sec != 1 else ''}"
            with st.status(label, type="compact", state="complete"):
                for step in steps:
                    with st.status(step["label"], type="step", state="complete"):
                        st.markdown(step["detail"])
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            st.feedback("thumbs", key=f"feedback_{msg['id']}", persist_state="session")

# ------------------------------------------------------------------- Human-in-the-Loop Gate
pending = st.session_state.pending_interrupts.get(open_id)
if pending:
    with st.chat_message("assistant"):
        with st.container(border=True):
            st.markdown(f"#### Approval needed: {pending.get('reason', 'Review draft')}")
            st.caption(
                f"Occupation: **{pending.get('occupation', 'N/A')}** | "
                f"Pathway intent: **{pending.get('intent', 'N/A')}**"
            )
            with st.expander("Preview draft before finalizing", expanded=True):
                st.markdown(pending.get("draft", ""))

            notes = st.text_input(
                "Revision instructions (optional)",
                key=f"revise_notes_{open_id}",
                placeholder="e.g., Emphasize 6 years Python/AWS experience and immediate availability",
            )
            with st.container(horizontal=True):
                approve_clicked = st.button(
                    "Approve & finalize",
                    icon=":material/check_circle:",
                    type="primary",
                    key=f"approve_{open_id}",
                )
                revise_clicked = st.button(
                    "Revise with notes",
                    icon=":material/edit:",
                    key=f"revise_{open_id}",
                )

        if approve_clicked or revise_clicked:
            action = "approve" if approve_clicked else "revise"
            resume_cmd = Command(resume={"action": action, "notes": notes.strip()})
            steps, elapsed, new_interrupt, values = _run_graph_stream(
                graph, resume_cmd, thread_config
            )
            if new_interrupt is not None:
                st.session_state.pending_interrupts[open_id] = new_interrupt
            else:
                st.session_state.pending_interrupts.pop(open_id, None)
                final_text = values.get("final_response") or values.get("draft", "")
                messages.append(
                    {
                        "id": uuid.uuid4().hex,
                        "role": "assistant",
                        "content": final_text,
                        "steps": steps,
                        "seconds": elapsed,
                        "followups": values.get("followups", []),
                    }
                )
            st.rerun()

# ------------------------------------------------------------------- Input & Suggestions
followup_slot = st.bottom.empty()
prompt = st.chat_input(
    "Ask about NZ visa sponsorship, Green List roles, salary thresholds, or cover letters",
    submit_mode="disable",
    disabled=bool(pending),
)

if not messages and not pending:
    suggestions_slot = st.empty()
    picked_start = suggestions_slot.pills(
        "Try asking",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key=f"start_pills_{open_id}",
    )
    if picked_start:
        prompt = SUGGESTIONS[picked_start]
    if prompt:
        suggestions_slot.empty()

followups = messages[-1].get("followups", []) if (messages and messages[-1]["role"] == "assistant") else []
if not prompt and not pending and followups:
    fu_key = f"followup_{messages[-1]['id']}"
    if picked_fu := st.session_state.get(fu_key):
        prompt = picked_fu
    else:
        with followup_slot.container():
            st.pills(
                "Follow-up suggestions",
                followups,
                label_visibility="collapsed",
                wrap=False,
                key=fu_key,
            )

# ------------------------------------------------------------------- Run Agent on Prompt
if prompt:
    if open_id not in st.session_state.chat_titles:
        st.session_state.chat_titles[open_id] = prompt[:44]

    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    # Move active chat to end so most recent appears first in sidebar
    chats[open_id] = chats.pop(open_id)

    with st.chat_message("user"):
        st.markdown(prompt)

    context_str = _chat_context_summary(messages[:-1])
    initial_state = make_initial_state(prompt, chat_history=context_str)

    with st.chat_message("assistant"):
        steps, elapsed, interrupt_payload, values = _run_graph_stream(
            graph, initial_state, thread_config
        )
        if interrupt_payload is not None:
            st.session_state.pending_interrupts[open_id] = interrupt_payload
            st.rerun()
        else:
            final_text = values.get("final_response") or values.get("draft", "")
            st.markdown(final_text)
            messages.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": final_text,
                    "steps": steps,
                    "seconds": elapsed,
                    "followups": values.get("followups", []),
                }
            )
            st.rerun()
