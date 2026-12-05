"""
nz_visa_graph.py — LangGraph AI Agent for New Zealand Jobs & Visa Sponsorship.

Combines all LangGraph patterns from Mission 6 into a domain-specific agent:
  1. AI Routing (structured output intake classification)
  2. Fast-path vs. Deep-analysis conditional branching
  3. Parallel fan-out / fan-in (Green List, Wage Threshold, Employer Market)
  4. Self-review quality loop (draft -> review -> rewrite up to MAX_REWRITES)
  5. Human-in-the-loop interrupt & resume (pitch/strategy approval gate)
  6. Checkpointing via MemorySaver for stateful pause/resume
"""

from __future__ import annotations

import json
import operator
import os
import urllib.request
from typing import Annotated, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from models import get_model, which_provider

PASS_MARK = 7
MAX_REWRITES = 2
NZ_MEDIAN_WAGE_ANNUAL = 69_805  # ~NZD $33.56/hr * 40h * 52w benchmark

# Curated NZ Immigration & Job Market reference data (advisory reference;
# users should always verify live settings at immigration.govt.nz).
GREEN_LIST_TIER_1 = {
    "software engineer", "developer", "devops", "cloud engineer", "cybersecurity",
    "ict security", "data engineer", "civil engineer", "structural engineer",
    "electrical engineer", "mechanical engineer", "registered nurse", "nurse",
    "doctor", "medical practitioner", "construction project manager",
    "quantity surveyor", "veterinarian", "secondary teacher",
}

GREEN_LIST_TIER_2 = {
    "early childhood teacher", "electrician", "plumber", "diesel mechanic",
    "automotive electrician", "chef", "dairy farmer", "telecommunications technician",
}

NZ_REGIONAL_DEMAND = {
    "auckland": "Highest volume of INZ Accredited Employers across Tech/SaaS, Finance, Healthcare, and Infrastructure.",
    "wellington": "Strong demand in GovTech, Enterprise Software, Cyber Security, Policy, and Civil Engineering.",
    "christchurch": "Growing hub for AgriTech, Aerospace, Civil/Structural Engineering, and Advanced Manufacturing.",
    "waikato": "Strong Agri-business, Logistics, Healthcare (Te Whatu Ora), and Engineering demand around Hamilton.",
    "bay of plenty": "Horticulture/Agri-supply chain, Port Logistics (Tauranga), Construction, and Healthcare.",
    "otago": "Healthcare, Tourism/Hospitality leadership, and Tech startups in Dunedin & Queenstown.",
}


class IntakeProfile(BaseModel):
    intent: Literal["visa_assessment", "job_search", "cover_letter", "general_qa"] = Field(
        description=(
            "visa_assessment: user asks if they/a role qualify for NZ visa sponsorship; "
            "job_search: user wants to find NZ visa-sponsored jobs or accredited employers; "
            "cover_letter: user wants a visa-ready cover letter or employer sponsorship pitch; "
            "general_qa: general factual question about NZ visas (AEWV, Green List, SMC)."
        )
    )
    occupation: str = Field(default="Not specified", description="Target job title or occupation")
    salary_nzd: int = Field(
        default=0,
        description="Annual salary in NZD as a whole number (convert hourly * 2080 if given hourly, 0 if not mentioned)",
    )
    experience_years: int = Field(default=0, description="Years of relevant experience, 0 if not mentioned")
    location: str = Field(default="New Zealand (Any)", description="Target NZ city or region")
    has_job_offer: bool = Field(default=False, description="True if user states they already have a NZ job offer")


class QualityReview(BaseModel):
    score: int = Field(description="Quality and accuracy score from 1 to 10")
    feedback: str = Field(description="One concise sentence on what to improve or confirm")


class FollowUps(BaseModel):
    suggestions: list[str] = Field(
        description="3 short, natural follow-up questions (under 8 words each) the user might ask next"
    )


class VisaAgentState(TypedDict):
    user_query: str
    chat_history: str
    intent: str
    occupation: str
    salary_nzd: int
    experience_years: int
    location: str
    has_job_offer: bool
    checks: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]
    draft: str
    score: int
    review_feedback: str
    rewrites: Annotated[int, operator.add]
    needs_human: bool
    human_decision: str
    human_notes: str
    final_response: str
    followups: list[str]


def _get_llm(temperature: float = 0.0, max_tokens: int = 700):
    return get_model(temperature=temperature, max_tokens=max_tokens)


def serper_key() -> str:
    return os.getenv("SERPER_API_KEY", "").strip()


def gemini_key() -> str:
    return (os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")).strip()


def live_search_provider() -> str:
    if serper_key():
        return "Serper"
    if gemini_key():
        return "Gemini"
    return "none"


def _serper_search(query: str, num: int = 4) -> str:
    """Run a live Google Search in NZ region via Serper.dev."""
    req = urllib.request.Request(
        "https://google.serper.dev/search",
        data=json.dumps({"q": query, "gl": "nz", "num": num}).encode("utf-8"),
        headers={"X-API-KEY": serper_key(), "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    lines: list[str] = []
    if ab := data.get("answerBox"):
        ans = ab.get("answer") or ab.get("snippet")
        if ans:
            lines.append(f"- **Direct answer**: {ans}")

    for item in data.get("organic", [])[:num]:
        title = item.get("title", "Source")
        snippet = item.get("snippet", "")
        link = item.get("link", "")
        lines.append(f"- [{title}]({link}): {snippet}")

    return "\n".join(lines)


def _live_nz_search(query: str) -> tuple[str, str]:
    """Fetch live NZ immigration/job data via Serper (primary) or Gemini (fallback).

    Returns (summary_text, status_note). Falls back gracefully on missing keys or errors.
    """
    if serper_key():
        try:
            text = _serper_search(query)
            if text:
                return text, "Live data retrieved via Serper Google Search (NZ)."
        except Exception as exc:
            serper_err = f"Serper search error ({type(exc).__name__})"
            if not gemini_key():
                return "", f"{serper_err} — using built-in benchmarks."
        else:
            return "", "Serper returned no results — using built-in benchmarks."

    key = gemini_key()
    if not key:
        return "", "No live search key set — using built-in NZ visa benchmarks."

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=(
                "Search for the latest official New Zealand Immigration (immigration.govt.nz) "
                "rules, wage thresholds, Green List updates, or accredited employer job market "
                f"details relevant to this query. Be concise (3-4 bullet points) and cite dates/rates:\n\n{query}"
            ),
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())]
            ),
        )
        text = (resp.text or "").strip()
        if not text:
            return "", "Gemini live search returned empty response; using built-in benchmarks."
        return text, "Live data retrieved via Gemini Google Search grounding."
    except Exception as exc:
        msg = str(exc)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            return "", "Gemini API quota exhausted (429) — fell back to built-in NZ visa benchmarks."
        return "", f"Gemini live search unavailable ({type(exc).__name__}) — using built-in benchmarks."


# ------------------------------------------------------------------- Nodes

def intake_router(state: VisaAgentState) -> dict:
    """Classify the user's request and extract structured NZ job/visa parameters."""
    llm = _get_llm(temperature=0.0, max_tokens=300)
    classifier = llm.with_structured_output(IntakeProfile)
    prompt = (
        "You are an intake router for a New Zealand Jobs & Visa Sponsorship AI Advisor.\n"
        "Classify the user's message and extract any mentioned occupation, annual NZD salary, "
        "years of experience, NZ location, and whether they already have a job offer.\n\n"
        f"Recent context:\n{state.get('chat_history', 'None')}\n\n"
        f"User message:\n{state['user_query']}"
    )
    profile = classifier.invoke(prompt)
    return {
        "intent": profile.intent,
        "occupation": profile.occupation,
        "salary_nzd": profile.salary_nzd,
        "experience_years": profile.experience_years,
        "location": profile.location,
        "has_job_offer": profile.has_job_offer,
        "trace": [
            f"Intake: intent={profile.intent}, role={profile.occupation}, "
            f"salary_nzd={profile.salary_nzd}, location={profile.location}"
        ],
    }


def route_after_intake(state: VisaAgentState) -> list[str]:
    if state["intent"] == "general_qa":
        return ["fast_qa"]
    return [
        "check_green_list",
        "check_wage_threshold",
        "check_employer_market",
        "check_live_inz_policy",
    ]


def fast_qa(state: VisaAgentState) -> dict:
    """Fast path for general NZ visa sponsorship Q&A, enriched with live Gemini Search when available."""
    live_info, live_note = _live_nz_search(state["user_query"])
    live_section = f"\n\nLatest live web context:\n{live_info}" if live_info else ""

    llm = _get_llm(temperature=0.2, max_tokens=650)
    prompt = (
        "You are an expert New Zealand Jobs & Visa Sponsorship Advisor.\n"
        "Answer the user's question clearly and concisely using accurate NZ immigration concepts "
        "(e.g., AEWV - Accredited Employer Work Visa, Green List Tier 1 Straight to Residence, "
        "Green List Tier 2 Work to Residence, Skilled Migrant Category 6-point system, Job Check).\n"
        "Remind the user to verify current settings on immigration.govt.nz.\n\n"
        f"Recent context:\n{state.get('chat_history', 'None')}\n\n"
        f"Question: {state['user_query']}{live_section}"
    )
    reply = llm.invoke(prompt)
    text = reply.content.strip()

    followups = [
        "Check my occupation eligibility",
        "Find accredited NZ employers",
        "Draft a sponsorship pitch",
    ]
    return {
        "final_response": text,
        "followups": followups,
        "trace": [f"Fast Q&A: answered general NZ visa question ({live_note})"],
    }


def check_green_list(state: VisaAgentState) -> dict:
    """Parallel check 1: Green List Tier 1 / Tier 2 & ANZSCO pathway."""
    occ = state["occupation"].lower()
    if any(k in occ for k in GREEN_LIST_TIER_1):
        finding = (
            f"Green List Tier 1 (Straight to Residence): '{state['occupation']}' aligns with "
            "Tier 1 fast-track residence eligibility (requires a job offer from an Accredited Employer "
            "meeting role-specific qualification/registration/wage rules)."
        )
    elif any(k in occ for k in GREEN_LIST_TIER_2):
        finding = (
            f"Green List Tier 2 (Work to Residence): '{state['occupation']}' aligns with "
            "Tier 2 — eligible for residence after 24 months of eligible NZ work."
        )
    else:
        finding = (
            f"AEWV / Skilled Migrant Pathway: '{state['occupation']}' is not matched to a standard "
            "Green List keyword; primary sponsorship route is the Accredited Employer Work Visa (AEWV) "
            "plus potential Skilled Migrant Category (6-point system) depending on qualification & NZD wage."
        )
    return {
        "checks": [finding],
        "trace": ["Parallel check 1: Green List & ANZSCO pathway evaluated"],
    }


def check_wage_threshold(state: VisaAgentState) -> dict:
    """Parallel check 2: NZD salary vs median wage & sponsorship thresholds."""
    sal = state["salary_nzd"]
    if sal <= 0:
        finding = (
            f"Wage Benchmark: No salary specified. Reference NZ median wage benchmark is ~NZD ${NZ_MEDIAN_WAGE_ANNUAL:,}/yr "
            "(~NZD $33.56/hr). Higher-skill or Green List roles may have specific minimum thresholds."
        )
    elif sal >= NZ_MEDIAN_WAGE_ANNUAL:
        finding = (
            f"Wage Benchmark Passed: NZD ${sal:,}/yr meets/exceeds the ~NZD ${NZ_MEDIAN_WAGE_ANNUAL:,}/yr "
            "median wage reference, supporting AEWV & Skilled Migrant Category pathways."
        )
    else:
        finding = (
            f"Wage Benchmark Alert: NZD ${sal:,}/yr is below the ~NZD ${NZ_MEDIAN_WAGE_ANNUAL:,}/yr "
            "median wage reference. Sector agreements, market-rate exemptions, or negotiation may be needed."
        )
    return {
        "checks": [finding],
        "trace": ["Parallel check 2: NZD wage threshold evaluated"],
    }


def check_employer_market(state: VisaAgentState) -> dict:
    """Parallel check 3: Accredited Employer landscape & regional NZ demand."""
    loc_lower = state["location"].lower()
    matched_region = None
    for region, note in NZ_REGIONAL_DEMAND.items():
        if region in loc_lower:
            matched_region = f"{region.title()}: {note}"
            break
    if not matched_region:
        matched_region = (
            "National NZ Market: Focus on INZ Accredited Employers (searchable on immigration.govt.nz) "
            "across Auckland, Wellington, and Christchurch; target roles with 'Visa Sponsorship' or 'Accredited Employer'."
        )
    offer_note = (
        "User already has a job offer — verify employer's INZ accreditation and Job Check token."
        if state["has_job_offer"]
        else "No job offer yet — prioritize employers already holding INZ Accreditation to cut hiring friction."
    )
    return {
        "checks": [f"{matched_region} {offer_note}"],
        "trace": ["Parallel check 3: NZ employer accreditation & regional demand evaluated"],
    }


def check_live_inz_policy(state: VisaAgentState) -> dict:
    """Parallel check 4: Live NZ immigration & job market search via Gemini Google Search."""
    search_query = (
        f"New Zealand {state['occupation']} visa sponsorship AEWV Green List "
        f"median wage threshold {state['location']} 2026 immigration.govt.nz"
    )
    live_info, live_note = _live_nz_search(search_query)
    if live_info:
        return {
            "checks": [f"Live INZ / Market Update (Web Search):\n{live_info}"],
            "trace": [f"Parallel check 4: {live_note}"],
        }
    return {
        "checks": [f"Live Update Status: {live_note}"],
        "trace": [f"Parallel check 4: {live_note}"],
    }


def draft_advisory(state: VisaAgentState) -> dict:
    """Synthesize parallel checks into an actionable NZ visa/job advisory or cover letter."""
    llm = _get_llm(temperature=0.2, max_tokens=850)
    checks_text = "\n".join(f"- {c}" for c in state.get("checks", []))

    revision_note = ""
    if state.get("review_feedback"):
        revision_note += f"\n\nReviewer feedback to address: {state['review_feedback']}"
    if state.get("human_notes"):
        revision_note += f"\n\nUser customization notes to incorporate: {state['human_notes']}"

    intent_instructions = {
        "visa_assessment": (
            "Provide a structured NZ Visa Sponsorship Eligibility Assessment: "
            "1) Recommended Visa Pathway, 2) Wage & Green List Analysis, 3) Actionable Next Steps."
        ),
        "job_search": (
            "Provide a targeted NZ Sponsored Job Search Playbook: "
            "1) Best Visa Fit, 2) Top NZ Regions & Employer Types to Target, 3) How to Approach Accredited Employers."
        ),
        "cover_letter": (
            "Draft a crisp, persuasive NZ Employer Sponsorship Cover Letter / Outreach Pitch "
            "that reassures the hiring manager about AEWV/Green List sponsorship simplicity, "
            "plus a brief checklist of what to attach."
        ),
    }

    prompt = (
        "You are an expert New Zealand Jobs & Visa Sponsorship AI Advisor.\n"
        f"Goal: {intent_instructions.get(state['intent'], intent_instructions['visa_assessment'])}\n\n"
        f"Candidate Profile:\n"
        f"- Occupation: {state['occupation']}\n"
        f"- Salary (NZD): {state['salary_nzd'] or 'Not specified'}\n"
        f"- Experience: {state['experience_years']} years\n"
        f"- Location: {state['location']}\n"
        f"- Has Job Offer: {state['has_job_offer']}\n\n"
        f"Specialist Checks:\n{checks_text}\n\n"
        f"User Request:\n{state['user_query']}"
        f"{revision_note}\n\n"
        "Be practical, accurate, and concise. End with a short note to verify live rules on immigration.govt.nz."
    )
    reply = llm.invoke(prompt)
    return {
        "draft": reply.content.strip(),
        "rewrites": 1,
        "trace": [f"Drafted advisory (pass #{state.get('rewrites', 0) + 1})"],
    }


def review_advisory(state: VisaAgentState) -> dict:
    """Self-review loop node: score draft quality and completeness."""
    llm = _get_llm(temperature=0.0, max_tokens=200)
    reviewer = llm.with_structured_output(QualityReview)
    prompt = (
        "Score this New Zealand visa sponsorship advisory response from 1 to 10.\n"
        "Check that it directly answers the user's request, accurately reflects the specialist checks, "
        "and gives clear next steps without hallucinating guaranteed visa approval.\n\n"
        f"User Request: {state['user_query']}\n\n"
        f"Draft:\n{state['draft']}"
    )
    result = reviewer.invoke(prompt)
    return {
        "score": result.score,
        "review_feedback": result.feedback,
        "trace": [f"Quality review: score {result.score}/10 — {result.feedback}"],
    }


def check_quality(state: VisaAgentState) -> str:
    if state["score"] >= PASS_MARK or state["rewrites"] >= MAX_REWRITES:
        return "gate_check"
    return "rewrite"


def gate_check(state: VisaAgentState) -> dict:
    """Determine if human-in-the-loop approval is required before finalizing."""
    is_cover_letter = state["intent"] == "cover_letter"
    is_borderline_wage = 0 < state["salary_nzd"] < NZ_MEDIAN_WAGE_ANNUAL
    needs_human = (is_cover_letter or is_borderline_wage) and state.get("human_decision", "") == ""
    return {
        "needs_human": needs_human,
        "trace": [
            "Approval gate: pausing for human review"
            if needs_human
            else "Approval gate: auto-approved"
        ],
    }


def route_human_gate(state: VisaAgentState) -> str:
    if state["needs_human"]:
        return "human_review"
    return "finalize"


def human_review(state: VisaAgentState) -> dict:
    """Pause the graph with LangGraph interrupt() so the user can approve or revise."""
    decision_payload = interrupt(
        {
            "reason": (
                "Cover letter / employer pitch ready for your review"
                if state["intent"] == "cover_letter"
                else f"Borderline salary (NZD ${state['salary_nzd']:,}/yr < median benchmark) — confirm strategy"
            ),
            "occupation": state["occupation"],
            "intent": state["intent"],
            "draft": state["draft"],
            "checks": state["checks"],
        }
    )
    # decision_payload is expected to be {"action": "approve" | "revise", "notes": "..."}
    if isinstance(decision_payload, dict):
        action = decision_payload.get("action", "approve")
        notes = decision_payload.get("notes", "")
    else:
        action = str(decision_payload)
        notes = ""

    return {
        "human_decision": action,
        "human_notes": notes,
        "needs_human": False,
        "trace": [f"Human review: {action}" + (f" ({notes})" if notes else "")],
    }


def after_human(state: VisaAgentState) -> str:
    if state.get("human_decision") == "revise":
        return "revise"
    return "finalize"


def finalize_response(state: VisaAgentState) -> dict:
    """Finalize the advisory and generate 3 contextual follow-up chips."""
    followups = [
        "Draft an employer sponsorship pitch",
        "Compare AEWV vs Green List",
        "Check NZ salary benchmarks",
    ]
    try:
        llm = _get_llm(temperature=0.2, max_tokens=150)
        fu = llm.with_structured_output(FollowUps).invoke(
            "Generate 3 short follow-up prompts (under 8 words each) for a user exploring "
            f"New Zealand visa sponsorship for '{state['occupation']}' ({state['intent']})."
        )
        if fu.suggestions:
            followups = fu.suggestions[:3]
    except Exception:
        pass

    return {
        "final_response": state["draft"],
        "followups": followups,
        "trace": ["Finalized response"],
    }


# ------------------------------------------------------------------- Graph Builder

def build_nz_visa_graph():
    """Compile the graph with true parallel fan-out from intake_router."""
    builder = StateGraph(VisaAgentState)

    builder.add_node("intake_router", intake_router)
    builder.add_node("fast_qa", fast_qa)
    builder.add_node("check_green_list", check_green_list)
    builder.add_node("check_wage_threshold", check_wage_threshold)
    builder.add_node("check_employer_market", check_employer_market)
    builder.add_node("check_live_inz_policy", check_live_inz_policy)
    builder.add_node("draft_advisory", draft_advisory)
    builder.add_node("review_advisory", review_advisory)
    builder.add_node("gate_check", gate_check)
    builder.add_node("human_review", human_review)
    builder.add_node("finalize_response", finalize_response)

    builder.add_edge(START, "intake_router")
    builder.add_conditional_edges(
        "intake_router",
        route_after_intake,
        [
            "fast_qa",
            "check_green_list",
            "check_wage_threshold",
            "check_employer_market",
            "check_live_inz_policy",
        ],
    )
    builder.add_edge("fast_qa", END)

    builder.add_edge("check_green_list", "draft_advisory")
    builder.add_edge("check_wage_threshold", "draft_advisory")
    builder.add_edge("check_employer_market", "draft_advisory")
    builder.add_edge("check_live_inz_policy", "draft_advisory")

    builder.add_edge("draft_advisory", "review_advisory")
    builder.add_conditional_edges(
        "review_advisory",
        check_quality,
        {"rewrite": "draft_advisory", "gate_check": "gate_check"},
    )
    builder.add_conditional_edges(
        "gate_check",
        route_human_gate,
        {"human_review": "human_review", "finalize": "finalize_response"},
    )
    builder.add_conditional_edges(
        "human_review",
        after_human,
        {"revise": "draft_advisory", "finalize": "finalize_response"},
    )
    builder.add_edge("finalize_response", END)

    return builder.compile(checkpointer=MemorySaver())


def provider_status() -> str:
    return which_provider()


def make_initial_state(user_query: str, chat_history: str = "") -> dict:
    return {
        "user_query": user_query,
        "chat_history": chat_history,
        "intent": "",
        "occupation": "",
        "salary_nzd": 0,
        "experience_years": 0,
        "location": "New Zealand (Any)",
        "has_job_offer": False,
        "checks": [],
        "trace": [],
        "draft": "",
        "score": 0,
        "review_feedback": "",
        "rewrites": 0,
        "needs_human": False,
        "human_decision": "",
        "human_notes": "",
        "final_response": "",
        "followups": [],
    }
