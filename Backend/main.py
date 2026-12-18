import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, TypedDict

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import traceable
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Environment bootstrap and model resolution
# ---------------------------------------------------------------------------


def bootstrap_environment() -> None:
    """Discover and load .env configuration from standard project locations."""
    here = Path(__file__).resolve().parent
    candidate_paths = (
        here / ".env",
        here.parent / ".env",
        here.parent / "Notebooks" / ".env",
    )
    for env_file in candidate_paths:
        if env_file.is_file():
            load_dotenv(env_file, override=False)

    # Align Gemini key naming so langchain-google-genai picks it up automatically.
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key and not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = gemini_key


def resolve_llm_target() -> str:
    """Select the active provider:model identifier from environment config."""
    explicit_model = os.getenv("MODEL_NAME")
    if explicit_model:
        return explicit_model
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return "google_genai:gemini-3.5-flash-lite"
    return "groq:openai/gpt-oss-20b"


bootstrap_environment()
ACTIVE_LLM_TARGET = resolve_llm_target()


@lru_cache(maxsize=1)
def create_llm():
    """Instantiate and cache the configured chat model."""
    return init_chat_model(ACTIVE_LLM_TARGET)


# ---------------------------------------------------------------------------
# Domain knowledge corpus & simulated operational records
# ---------------------------------------------------------------------------

KNOWLEDGE_CORPUS: list[Document] = [
    Document(
        page_content=(
            "Return and Reimbursement Guidelines: Items may be returned within 30 calendar days "
            "from the recorded delivery timestamp. If a shipment remains undelivered beyond 10 "
            "days from dispatch, buyers qualify for either a complete reimbursement or a no-cost "
            "reshipment. Verified reimbursements settle back to the original card or bank account "
            "in 5 to 7 working days."
        ),
        metadata={"topic": "return_guidelines"},
    ),
    Document(
        page_content=(
            "Shipping and Dispatch Guidelines: Standard parcel transit takes between 3 and 7 "
            "working days. An automated tracking link is emailed once the warehouse dispatches "
            "the parcel. Destination edits are permitted strictly prior to carrier handoff."
        ),
        metadata={"topic": "shipping_guidelines"},
    ),
    Document(
        page_content=(
            "Payment Dispute Guidelines: Double billing alerts, unrecognized card holds, and "
            "chargeback inquiries are routed exclusively to Finance Operations and require manual "
            "agent sign-off before releasing any funds."
        ),
        metadata={"topic": "payment_guidelines"},
    ),
]

ORDER_REGISTRY: dict[str, dict[str, Any]] = {
    "ORD-7801": {"state": "in_transit", "elapsed_days": 12, "carrier": "BlueDart"},
    "ORD-7802": {"state": "delivered", "elapsed_days": 3, "carrier": "Delhivery"},
    "ORD-7803": {"state": "processing", "elapsed_days": 1, "carrier": "Pending"},
}

BENCHMARK_SUITE: list[dict[str, str]] = [
    {"prompt": "My package ORD-7801 still hasn't reached me.", "expected": "shipping"},
    {"prompt": "Please cancel and send my money back for this purchase.", "expected": "reimbursement"},
    {"prompt": "My credit card shows two identical debits.", "expected": "payment"},
    {"prompt": "Do you have gift vouchers available?", "expected": "general"},
    {"prompt": "Carrier tracking hasn't moved in nine days.", "expected": "shipping"},
    {"prompt": "The product arrived cracked, I need a full return.", "expected": "reimbursement"},
]


# ---------------------------------------------------------------------------
# Thread-safe telemetry and approval queue store
# ---------------------------------------------------------------------------


class RuntimeMetricsStore:
    """In-memory telemetry store for dashboard KPIs, traces, and paused approvals."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self.executions = 0
        self.failures = 0
        self.cumulative_ms = 0.0
        self.intent_totals: dict[str, int] = {
            "shipping": 0,
            "reimbursement": 0,
            "payment": 0,
            "general": 0,
        }
        self.channel_totals: dict[str, int] = {
            "assistant": 0,
            "workflow": 0,
            "agent": 0,
            "rag": 0,
            "triage": 0,
            "tone_chat": 0,
        }
        self.awaiting_review: dict[str, dict[str, Any]] = {}
        self.recent_traces: list[dict[str, Any]] = []
        self.latest_benchmark: dict[str, Any] | None = None

    @staticmethod
    def utc_clock() -> str:
        return datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

    def log_execution(
        self,
        channel: str,
        user_input: str,
        outcome: str,
        duration_ms: float,
        intent: str | None = None,
        thread_ref: str | None = None,
        payload_snapshot: Any = None,
    ) -> None:
        with self._guard:
            self.executions += 1
            self.cumulative_ms += duration_ms
            if outcome == "error":
                self.failures += 1
            if channel in self.channel_totals:
                self.channel_totals[channel] += 1
            if intent and intent in self.intent_totals:
                self.intent_totals[intent] += 1

            record = {
                "trace_id": uuid.uuid4().hex[:8],
                "timestamp": self.utc_clock(),
                "channel": channel,
                "input": user_input[:140],
                "outcome": outcome,
                "intent": intent or "-",
                "thread_ref": thread_ref or "-",
                "duration_ms": round(duration_ms, 1),
                "snapshot": payload_snapshot,
            }
            self.recent_traces.insert(0, record)
            del self.recent_traces[50:]

    def queue_approval(self, thread_ref: str, prompt_text: str, intent: str | None, notice: str) -> None:
        with self._guard:
            self.awaiting_review[thread_ref] = {
                "thread_id": thread_ref,
                "question": prompt_text,
                "intent": intent or "payment",
                "notice": notice,
                "queued_at": self.utc_clock(),
            }

    def clear_approval(self, thread_ref: str) -> None:
        with self._guard:
            self.awaiting_review.pop(thread_ref, None)

    def save_benchmark(self, summary: dict[str, Any]) -> None:
        with self._guard:
            self.latest_benchmark = summary

    def snapshot(self) -> dict[str, Any]:
        with self._guard:
            avg_ms = round(self.cumulative_ms / self.executions, 1) if self.executions else 0.0
            return {
                "langsmith_enabled": os.getenv("LANGSMITH_TRACING", "").lower() == "true",
                "total_runs": self.executions,
                "error_count": self.failures,
                "avg_latency_ms": avg_ms,
                "intent_counts": dict(self.intent_totals),
                "channel_counts": dict(self.channel_totals),
                "pending_approvals": list(self.awaiting_review.values()),
                "activity_log": list(self.recent_traces),
                "orders": dict(ORDER_REGISTRY),
                "policies": [
                    {"topic": doc.metadata.get("topic"), "content": doc.page_content}
                    for doc in KNOWLEDGE_CORPUS
                ],
                "last_eval": self.latest_benchmark,
            }


METRICS = RuntimeMetricsStore()


# ---------------------------------------------------------------------------
# Vector index & grounded RAG helpers
# ---------------------------------------------------------------------------


def serialize_chunks(docs: list[Document]) -> str:
    """Join retrieved document chunks with their topic labels."""
    return "\n\n".join(f"[{doc.metadata['topic']}] {doc.page_content}" for doc in docs)


@lru_cache(maxsize=1)
def build_policy_index():
    """Chunk knowledge documents, embed them locally, and return a retriever."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    split_docs = text_splitter.split_documents(KNOWLEDGE_CORPUS)
    embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = InMemoryVectorStore.from_documents(split_docs, embedder)
    return vector_db.as_retriever(search_kwargs={"k": 2})


@lru_cache(maxsize=1)
def build_grounded_qa_chain():
    """Construct a strict RAG chain grounded exclusively on indexed policy chunks."""
    qa_prompt = ChatPromptTemplate.from_template(
        "Respond strictly using the reference material below. If the reference material "
        "does not cover the inquiry, reply that the information is unavailable.\n\n"
        "Reference:\n{reference}\n\nInquiry: {inquiry}"
    )
    retriever = build_policy_index()
    return (
        {"reference": retriever | serialize_chunks, "inquiry": RunnablePassthrough()}
        | qa_prompt
        | create_llm()
        | StrOutputParser()
    )


# ---------------------------------------------------------------------------
# LCEL tone-controlled chain & structured ticket triage
# ---------------------------------------------------------------------------


def build_tone_chain():
    """Construct a configurable LCEL prompt-to-text chain."""
    tone_template = ChatPromptTemplate.from_messages([
        (
            "system",
            "Act as a {persona}. Keep your writing style {style}. Never fabricate company rules.",
        ),
        ("human", "{inquiry}"),
    ])
    return tone_template | create_llm() | StrOutputParser()


class SupportClassification(BaseModel):
    """Schema describing the routed category, urgency, and owning team."""

    intent: Literal["shipping", "reimbursement", "payment", "general"]
    urgency: Literal["low", "medium", "high"]
    assigned_unit: str = Field(description="Department responsible for resolving this inquiry")


@lru_cache(maxsize=1)
def build_triage_pipeline():
    """Construct a structured-output classifier returning SupportClassification."""
    triage_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Classify the incoming customer message into SupportClassification without answering it. "
            "Use 'shipping' for delivery or tracking delays, 'reimbursement' for refunds or damaged "
            "items, 'payment' for duplicate charges or billing disputes, and 'general' for anything else.",
        ),
        ("human", "{message}"),
    ])
    return (
        {"message": RunnablePassthrough()}
        | triage_prompt
        | create_llm().with_structured_output(SupportClassification)
    )


# ---------------------------------------------------------------------------
# Tool definitions & autonomous LangChain / LangGraph agents
# ---------------------------------------------------------------------------


@tool
def fetch_shipment_record(reference_id: str) -> str:
    """Retrieve live transit state and elapsed days for an order reference like ORD-7801."""
    normalized = reference_id.strip().upper()
    entry = ORDER_REGISTRY.get(normalized)
    if not entry:
        return f"No record found for {normalized}."
    return str({"order_id": normalized, **entry})


@tool
def query_company_guidelines(topic_query: str) -> str:
    """Search indexed company guidelines for returns, shipping timelines, and payment disputes."""
    return serialize_chunks(build_policy_index().invoke(topic_query))


@lru_cache(maxsize=1)
def build_tool_executor():
    """Create a stateless tool-calling support agent."""
    return create_agent(
        model=create_llm(),
        tools=[fetch_shipment_record, query_company_guidelines],
        system_prompt=(
            "You are an operations support specialist. Always verify order data and company "
            "guidelines via tools before giving a final answer. Do not guess missing details."
        ),
    )


@lru_cache(maxsize=1)
def build_general_assistant():
    """Create a conversational assistant with persistent thread memory and tool access."""
    return create_agent(
        model=create_llm(),
        tools=[fetch_shipment_record, query_company_guidelines],
        checkpointer=InMemorySaver(),
        system_prompt=(
            "You are a capable, approachable AI Assistant. Answer general knowledge, coding, "
            "and academic questions clearly and concisely. Whenever a user asks about an order "
            "reference (such as ORD-7801 or ORD-7802) or return/shipping/payment rules, invoke "
            "your tools first so your answer matches actual records."
        ),
    )


# ---------------------------------------------------------------------------
# Conditional LangGraph workflow with human-in-the-loop checkpointer
# ---------------------------------------------------------------------------


class WorkflowContext(TypedDict, total=False):
    inquiry: str
    intent: str
    evidence: str
    reply: str


def triage_step(state: WorkflowContext) -> dict[str, str]:
    classified = build_triage_pipeline().invoke(state["inquiry"])
    return {"intent": classified.intent}


def shipment_step(state: WorkflowContext) -> dict[str, str]:
    id_match = re.search(r"\b(ORD-\d{4}|A\d{4})\b", state["inquiry"], re.IGNORECASE)
    target_id = id_match.group(1).upper() if id_match else "ORD-7801"
    record = ORDER_REGISTRY.get(target_id)
    if record:
        summary = (
            f"Order {target_id}: state={record['state']}, "
            f"elapsed_days={record['elapsed_days']}, carrier={record['carrier']}."
        )
    else:
        summary = f"Order {target_id} does not exist in the registry."
    return {"evidence": summary}


def guideline_step(state: WorkflowContext) -> dict[str, str]:
    matched_docs = build_policy_index().invoke(state["inquiry"])
    return {"evidence": serialize_chunks(matched_docs)}


def supervisor_gate(state: WorkflowContext) -> dict[str, str]:
    approval = interrupt({
        "inquiry": state["inquiry"],
        "prompt": "Approve escalation to Finance Operations? (yes/no)",
    })
    if approval == "yes":
        return {"reply": "Approved: ticket forwarded to Finance Operations for review."}
    return {"reply": "Declined: billing escalation closed by supervisor."}


def clarify_step(state: WorkflowContext) -> dict[str, str]:
    return {"reply": "Could you provide a bit more detail or an order ID (e.g., ORD-7801) so I can assist?"}


def draft_reply_step(state: WorkflowContext) -> dict[str, str]:
    reply_prompt = ChatPromptTemplate.from_template(
        "Draft a concise support reply grounded only in the facts below.\n\n"
        "Facts:\n{evidence}\n\nCustomer Message: {inquiry}"
    )
    chain = reply_prompt | create_llm() | StrOutputParser()
    output = chain.invoke({"evidence": state["evidence"], "inquiry": state["inquiry"]})
    return {"reply": output}


def select_branch(state: WorkflowContext) -> str:
    return state["intent"]


@lru_cache(maxsize=1)
def compile_support_flow():
    """Assemble and compile the stateful LangGraph routing graph with InMemorySaver."""
    graph_spec = StateGraph(WorkflowContext)
    graph_spec.add_node("triage", triage_step)
    graph_spec.add_node("lookup_shipment", shipment_step)
    graph_spec.add_node("fetch_guidelines", guideline_step)
    graph_spec.add_node("supervisor_gate", supervisor_gate)
    graph_spec.add_node("request_details", clarify_step)
    graph_spec.add_node("draft_reply", draft_reply_step)

    graph_spec.add_edge(START, "triage")
    graph_spec.add_conditional_edges(
        "triage",
        select_branch,
        {
            "shipping": "lookup_shipment",
            "reimbursement": "fetch_guidelines",
            "payment": "supervisor_gate",
            "general": "request_details",
        },
    )
    graph_spec.add_edge("lookup_shipment", "draft_reply")
    graph_spec.add_edge("fetch_guidelines", "draft_reply")
    graph_spec.add_edge("draft_reply", END)
    graph_spec.add_edge("supervisor_gate", END)
    graph_spec.add_edge("request_details", END)

    return graph_spec.compile(checkpointer=InMemorySaver())


# ---------------------------------------------------------------------------
# LangSmith-instrumented execution entrypoints
# ---------------------------------------------------------------------------


@traceable(name="conversational_agent_run")
def run_general_chat(prompt_text: str, session_ref: str) -> dict[str, Any]:
    return build_general_assistant().invoke(
        {"messages": [{"role": "user", "content": prompt_text}]},
        {"configurable": {"thread_id": session_ref}},
    )


@traceable(name="support_flow_run")
def run_support_flow(prompt_text: str, thread_ref: str) -> dict[str, Any]:
    return compile_support_flow().invoke(
        {"inquiry": prompt_text},
        {"configurable": {"thread_id": thread_ref}},
    )


def normalize_message_content(raw: Any) -> str:
    """Convert string or structured content blocks into plain text."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        segments = [
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in raw
        ]
        return "\n".join(seg for seg in segments if seg)
    return str(raw)


# ---------------------------------------------------------------------------
# FastAPI lifecycle, request schemas, and dashboard UI
# ---------------------------------------------------------------------------


@asynccontextmanager
async def app_lifespan(_: FastAPI):
    build_policy_index()
    compile_support_flow()
    yield


app = FastAPI(
    title="NexusSupport AI Workbench",
    description="Unified FastAPI backend combining LangChain, RAG, LangGraph HITL, and LangSmith evaluation",
    version="2.0.0",
    lifespan=app_lifespan,
)


class AskPayload(BaseModel):
    question: str
    session_id: str | None = None


class ToneChatPayload(BaseModel):
    question: str
    role: str = "customer operations specialist"
    tone: str = "clear and empathetic"


class TriagePayload(BaseModel):
    text: str


class InquiryPayload(BaseModel):
    question: str


class WorkflowPayload(BaseModel):
    question: str
    thread_id: str | None = None


class ResumePayload(BaseModel):
    thread_id: str
    decision: Literal["yes", "no"]


class OrderRecordPayload(BaseModel):
    order_id: str = Field(..., min_length=3, max_length=24)
    state: str = Field(..., min_length=2, max_length=40)
    elapsed_days: int = Field(..., ge=0, le=3650)
    carrier: str = Field(default="Standard", min_length=2, max_length=40)


class BenchmarkCase(BaseModel):
    prompt: str
    expected: Literal["shipping", "reimbursement", "payment", "general"]


class BenchmarkPayload(BaseModel):
    cases: list[BenchmarkCase] | None = None


WORKBENCH_UI = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NexusSupport AI Workbench</title>
  <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='8' fill='%234f46e5'/><text x='16' y='21' text-anchor='middle' fill='white' font-family='sans-serif' font-size='14' font-weight='bold'>NX</text></svg>" />
  <style>
    :root[data-theme="dark"] {
      --surface-0: #060a14;
      --surface-1: #0e1526;
      --surface-2: #151e34;
      --line: #24304e;
      --ink: #eef2ff;
      --ink-muted: #93a3c7;
      --primary: #6366f1;
      --cyan: #22d3ee;
      --ok: #10b981;
      --warn: #f59e0b;
      --danger: #ef4444;
      --card-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
    }
    :root[data-theme="light"] {
      --surface-0: #f1f5fb;
      --surface-1: #ffffff;
      --surface-2: #f8fafc;
      --line: #dbe3f0;
      --ink: #0f172a;
      --ink-muted: #64748b;
      --primary: #4f46e5;
      --cyan: #0891b2;
      --ok: #059669;
      --warn: #d97706;
      --danger: #dc2626;
      --card-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--surface-0);
      color: var(--ink);
      min-height: 100vh;
      display: grid;
      grid-template-columns: 256px 1fr;
    }
    @media (max-width: 960px) {
      body { grid-template-columns: 1fr; }
      .sidebar { position: static !important; height: auto !important; border-right: none !important; border-bottom: 1px solid var(--line); }
    }
    .sidebar {
      position: sticky; top: 0; height: 100vh;
      background: var(--surface-1);
      border-right: 1px solid var(--line);
      padding: 18px 14px;
      display: flex; flex-direction: column; gap: 18px;
    }
    .brand-row { display: flex; align-items: center; gap: 11px; padding: 4px 6px; }
    .brand-mark {
      width: 38px; height: 38px; border-radius: 11px; flex-shrink: 0;
      background: linear-gradient(135deg, var(--primary), var(--cyan));
      display: grid; place-items: center; color: #fff; font-weight: 800; font-size: 0.9rem;
    }
    .brand-row h1 { margin: 0; font-size: 0.98rem; }
    .brand-row p { margin: 2px 0 0; font-size: 0.74rem; color: var(--ink-muted); }
    .section-tag {
      font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em;
      color: var(--ink-muted); padding: 0 10px; margin-bottom: 6px; font-weight: 600;
    }
    .menu { display: flex; flex-direction: column; gap: 4px; }
    .menu-item {
      display: flex; align-items: center; justify-content: space-between;
      width: 100%; border: 1px solid transparent; background: transparent;
      color: var(--ink); padding: 10px 12px; border-radius: 10px;
      font-size: 0.88rem; font-weight: 500; cursor: pointer; text-align: left;
    }
    .menu-item:hover { background: var(--surface-2); }
    .menu-item.selected {
      background: rgba(99, 102, 241, 0.16);
      border-color: rgba(99, 102, 241, 0.45);
    }
    .alert-pill {
      font-size: 0.72rem; padding: 2px 7px; border-radius: 999px;
      background: rgba(245, 158, 11, 0.2); color: var(--warn); font-weight: 700;
      display: none;
    }
    .alert-pill.visible { display: inline-block; }
    .stack-card {
      margin-top: auto; padding: 12px; border-radius: 10px;
      background: var(--surface-2); border: 1px solid var(--line);
      font-size: 0.77rem; color: var(--ink-muted); line-height: 1.55;
    }
    .led {
      display: inline-block; width: 8px; height: 8px; border-radius: 50%;
      background: var(--ok); margin-right: 6px;
    }
    .workspace { display: flex; flex-direction: column; min-width: 0; }
    .header-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      padding: 14px 24px; border-bottom: 1px solid var(--line);
      background: var(--surface-1); flex-wrap: wrap;
    }
    .header-bar h2 { margin: 0; font-size: 1.06rem; }
    .header-bar span { font-size: 0.8rem; color: var(--ink-muted); }
    .header-controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .status-chip {
      font-size: 0.76rem; padding: 6px 10px; border-radius: 999px;
      background: var(--surface-2); border: 1px solid var(--line); color: var(--ok);
      display: inline-flex; align-items: center; gap: 6px;
    }
    .ghost-btn {
      background: var(--surface-2); color: var(--ink); border: 1px solid var(--line);
      padding: 7px 12px; border-radius: 8px; font-size: 0.82rem; cursor: pointer;
      text-decoration: none; font-weight: 500;
    }
    .ghost-btn:hover { border-color: var(--primary); }
    .stage { padding: 22px 24px; max-width: 1360px; width: 100%; margin: 0 auto; }
    .panel-view { display: none; }
    .panel-view.selected { display: block; }
    .metric-grid {
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px;
      margin-bottom: 18px;
    }
    @media (max-width: 1080px) { .metric-grid { grid-template-columns: repeat(2, 1fr); } }
    @media (max-width: 560px) { .metric-grid { grid-template-columns: 1fr; } }
    .box {
      background: var(--surface-1); border: 1px solid var(--line);
      border-radius: 14px; padding: 16px; box-shadow: var(--card-shadow);
    }
    .metric-name { font-size: 0.78rem; color: var(--ink-muted); margin-bottom: 6px; }
    .metric-num { font-size: 1.65rem; font-weight: 700; }
    .metric-note { font-size: 0.75rem; color: var(--ink-muted); margin-top: 4px; }
    .split-grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; margin-bottom: 18px; }
    .even-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 18px; }
    .chat-layout { display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; }
    @media (max-width: 1040px) { .split-grid, .even-grid, .chat-layout { grid-template-columns: 1fr; } }
    .box-header {
      display: flex; align-items: center; justify-content: space-between;
      margin-bottom: 14px; gap: 10px;
    }
    .box-header h3 { margin: 0; font-size: 0.96rem; }
    .subtext { color: var(--ink-muted); font-size: 0.82rem; }
    .channel-pills { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 12px; }
    .channel-pill {
      padding: 7px 12px; border-radius: 999px; border: 1px solid var(--line);
      background: var(--surface-2); color: var(--ink); font-size: 0.81rem; cursor: pointer;
    }
    .channel-pill.selected {
      background: var(--primary); border-color: var(--primary); color: #fff; font-weight: 600;
    }
    .quick-prompts { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 12px; }
    .prompt-chip {
      padding: 5px 10px; border-radius: 999px; border: 1px solid var(--line);
      background: var(--surface-2); color: var(--ink-muted); font-size: 0.77rem; cursor: pointer;
    }
    .prompt-chip:hover { color: var(--ink); border-color: var(--primary); }
    .thread-box {
      height: 400px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px;
      padding: 12px; border-radius: 11px; background: var(--surface-2); border: 1px solid var(--line);
      margin-bottom: 12px;
    }
    .bubble {
      padding: 11px 14px; border-radius: 12px; max-width: 90%;
      font-size: 0.89rem; line-height: 1.5; white-space: pre-wrap;
    }
    .bubble.human { align-self: flex-end; background: var(--primary); color: #fff; }
    .bubble.ai { align-self: flex-start; background: var(--surface-1); border: 1px solid var(--line); }
    .bubble.fail { align-self: flex-start; background: rgba(239, 68, 68, 0.14); border: 1px solid rgba(239, 68, 68, 0.45); color: #fca5a5; }
    input {
      width: 100%; background: var(--surface-2); color: var(--ink);
      border: 1px solid var(--line); border-radius: 9px;
      padding: 9px 12px; font-family: inherit; font-size: 0.88rem;
    }
    input:focus { outline: none; border-color: var(--primary); }
    .compose-row { display: flex; gap: 8px; }
    .compose-row input { flex: 1; }
    .pair-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 8px; }
    .action-btn {
      border: none; border-radius: 9px; padding: 9px 14px; font-size: 0.85rem;
      font-weight: 600; cursor: pointer; color: #fff; background: var(--primary);
    }
    .action-btn:disabled { opacity: 0.55; cursor: not-allowed; }
    .action-btn.ok { background: var(--ok); }
    .action-btn.danger { background: var(--danger); }
    .action-btn.compact { padding: 5px 10px; font-size: 0.76rem; border-radius: 7px; }
    .tag {
      display: inline-block; font-size: 0.72rem; padding: 3px 8px; border-radius: 999px;
      background: rgba(99, 102, 241, 0.18); border: 1px solid rgba(99, 102, 241, 0.4);
      color: var(--ink); font-weight: 600;
    }
    .tag.ok { background: rgba(16, 185, 129, 0.16); border-color: rgba(16, 185, 129, 0.45); color: var(--ok); }
    .tag.warn { background: rgba(245, 158, 11, 0.16); border-color: rgba(245, 158, 11, 0.45); color: var(--warn); }
    .tag.danger { background: rgba(239, 68, 68, 0.16); border-color: rgba(239, 68, 68, 0.45); color: var(--danger); }
    .bar-stack { display: flex; flex-direction: column; gap: 11px; }
    .bar-meta { display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 5px; }
    .bar-rail { height: 8px; border-radius: 999px; background: var(--surface-2); border: 1px solid var(--line); overflow: hidden; }
    .bar-value { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--primary), var(--cyan)); }
    .scroll-table { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { text-align: left; padding: 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
    th { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink-muted); }
    tr.row-link:hover { background: var(--surface-2); cursor: pointer; }
    .queue-card {
      padding: 12px; border-radius: 10px; background: var(--surface-2);
      border: 1px solid var(--line); margin-bottom: 10px;
    }
    pre {
      margin: 0; white-space: pre-wrap; word-break: break-word;
      font-size: 0.78rem; line-height: 1.45; color: var(--ink-muted);
      background: var(--surface-2); border: 1px solid var(--line);
      border-radius: 10px; padding: 12px; max-height: 460px; overflow-y: auto;
    }
    .diagram-frame {
      background: var(--surface-2); border: 1px solid var(--line);
      border-radius: 12px; padding: 16px; overflow-x: auto; text-align: center;
    }
    .g-node { fill: var(--surface-1); stroke: var(--line); stroke-width: 1.5; rx: 10; }
    .g-node.lit { stroke: var(--cyan); stroke-width: 2.5; fill: rgba(34, 211, 238, 0.12); }
    .g-label { fill: var(--ink); font-size: 12px; font-weight: 600; font-family: inherit; }
    .g-edge { stroke: var(--ink-muted); stroke-width: 1.5; fill: none; marker-end: url(#arrowhead); }
    .g-edge-text { fill: var(--ink-muted); font-size: 11px; font-family: inherit; }
  </style>
</head>
<body>
  <aside class="sidebar">
    <div class="brand-row">
      <div class="brand-mark">NX</div>
      <div>
        <h1>NexusSupport AI</h1>
        <p>LangChain · LangGraph · LangSmith</p>
      </div>
    </div>

    <div>
      <div class="section-tag">Navigation</div>
      <div class="menu" id="sidebar-menu">
        <button class="menu-item selected" data-panel="chat"><span>Ask AI Chat</span></button>
        <button class="menu-item" data-panel="metrics">
          <span>Overview Dashboard</span>
          <span id="review-badge" class="alert-pill">0</span>
        </button>
        <button class="menu-item" data-panel="topology"><span>LangGraph Workflow</span></button>
        <button class="menu-item" data-panel="benchmark"><span>LangSmith Eval</span></button>
        <button class="menu-item" data-panel="records"><span>Orders & Policies</span></button>
      </div>
    </div>

    <div class="stack-card">
      <div><span class="led"></span>FastAPI Backend Active</div>
      <div style="margin-top:4px;"><span class="led"></span>LangChain: Active</div>
      <div style="margin-top:2px;"><span class="led"></span>LangGraph: Active (7 Nodes)</div>
      <div id="ls-status" style="margin-top:2px;"><span class="led" style="background:var(--warn);"></span>LangSmith: checking...</div>
    </div>
  </aside>

  <div class="workspace">
    <header class="header-bar">
      <div>
        <h2 id="panel-heading">Ask AI Chat</h2>
        <span id="panel-caption">Ask any question and receive instant AI replies with LangGraph memory</span>
      </div>
      <div class="header-controls">
        <span class="status-chip"><span class="led" style="margin-right:0;"></span>System Online</span>
        <button class="ghost-btn" id="theme-switch" type="button">Toggle Theme</button>
        <button class="ghost-btn" id="sync-btn" type="button">Refresh</button>
        <a class="ghost-btn" href="/docs" target="_blank">Swagger API</a>
      </div>
    </header>

    <main class="stage">
      <!-- PANEL 1: ASK AI CHAT -->
      <section class="panel-view selected" id="panel-chat">
        <div class="chat-layout">
          <div class="box">
            <div class="box-header">
              <h3>Interactive Assistant</h3>
              <div style="display:flex; gap:6px;">
                <button class="prompt-chip" id="reset-session-btn" type="button">New Chat</button>
                <button class="prompt-chip" id="wipe-log-btn" type="button">Clear</button>
              </div>
            </div>
            <div class="channel-pills" id="channel-selector">
              <button class="channel-pill selected" data-channel="assistant">Smart Assistant</button>
              <button class="channel-pill" data-channel="workflow">LangGraph Support</button>
              <button class="channel-pill" data-channel="agent">LangChain Agent</button>
              <button class="channel-pill" data-channel="rag">Policy RAG</button>
              <button class="channel-pill" data-channel="triage">Classifier</button>
              <button class="channel-pill" data-channel="tone_chat">LCEL Chat</button>
            </div>
            <div class="quick-prompts" id="sample-strip"></div>
            <div class="thread-box" id="thread-box">
              <div class="bubble ai">Hello! Ask any question below — general topics, programming help, or order & policy lookups — and I will respond right here.</div>
            </div>
            <form id="ask-form">
              <div class="pair-row" id="tone-inputs" style="display:none;">
                <input id="persona-field" type="text" value="customer operations specialist" placeholder="Persona" />
                <input id="style-field" type="text" value="clear and empathetic" placeholder="Tone" />
              </div>
              <div class="compose-row">
                <input id="prompt-field" type="text" placeholder="Ask any question..." required />
                <button class="action-btn" id="submit-btn" type="submit">Send</button>
              </div>
            </form>
          </div>

          <div class="box">
            <div class="box-header">
              <h3>Live Execution Inspector</h3>
              <span class="tag" id="latency-tag">Ready</span>
            </div>
            <pre id="payload-view">Send a prompt to inspect structured classifications, retrieved guideline chunks, tool calls, or LangGraph execution state.</pre>
          </div>
        </div>
      </section>

      <!-- PANEL 2: OVERVIEW DASHBOARD -->
      <section class="panel-view" id="panel-metrics">
        <div class="metric-grid">
          <div class="box">
            <div class="metric-name">Total Executions</div>
            <div class="metric-num" id="stat-runs">0</div>
            <div class="metric-note" id="stat-errors">0 errors recorded</div>
          </div>
          <div class="box">
            <div class="metric-name">Average Latency</div>
            <div class="metric-num" id="stat-latency">0 ms</div>
            <div class="metric-note">End-to-end API response time</div>
          </div>
          <div class="box">
            <div class="metric-name">Pending Approvals</div>
            <div class="metric-num" id="stat-pending">0</div>
            <div class="metric-note">Paused payment escalations</div>
          </div>
          <div class="box">
            <div class="metric-name">Guidelines / Orders</div>
            <div class="metric-num" id="stat-assets">3 / 3</div>
            <div class="metric-note">Indexed policies / active orders</div>
          </div>
        </div>

        <div class="split-grid">
          <div class="box">
            <div class="box-header">
              <h3>Human-in-the-Loop Approval Queue</h3>
              <span class="subtext">Resume paused LangGraph threads</span>
            </div>
            <div id="approval-list">
              <div class="subtext">No tickets awaiting approval. Trigger a payment dispute in LangGraph Support to pause for review.</div>
            </div>
          </div>

          <div class="box">
            <div class="box-header">
              <h3>Intent & Channel Distribution</h3>
              <span class="subtext">Live execution breakdown</span>
            </div>
            <div class="bar-stack" id="intent-bars"></div>
            <div style="height:14px;"></div>
            <div class="bar-stack" id="channel-bars"></div>
          </div>
        </div>

        <div class="box">
          <div class="box-header">
            <h3>Recent Execution Traces</h3>
            <span class="subtext">Select any row to view full JSON in the inspector</span>
          </div>
          <div class="scroll-table">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Channel</th>
                  <th>Input</th>
                  <th>Intent</th>
                  <th>Thread</th>
                  <th>Latency</th>
                  <th>Outcome</th>
                </tr>
              </thead>
              <tbody id="trace-rows">
                <tr><td colspan="7" class="subtext">No runs logged yet.</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- PANEL 3: LANGGRAPH WORKFLOW -->
      <section class="panel-view" id="panel-topology">
        <div class="box" style="margin-bottom:16px;">
          <div class="box-header">
            <h3>LangGraph Conditional & HITL Topology</h3>
            <span class="tag ok" id="branch-tag">Branch: idle</span>
          </div>
          <div class="diagram-frame">
            <svg viewBox="0 0 840 300" width="100%" style="max-width:840px;">
              <defs>
                <marker id="arrowhead" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
                  <path d="M0,0 L0,6 L7,3 z" fill="#93a3c7" />
                </marker>
              </defs>
              <path class="g-edge" d="M110,150 L175,150" />
              <path class="g-edge" d="M295,135 L395,50" />
              <path class="g-edge" d="M295,145 L395,115" />
              <path class="g-edge" d="M295,155 L395,185" />
              <path class="g-edge" d="M295,165 L395,250" />
              <path class="g-edge" d="M535,50 L605,82" />
              <path class="g-edge" d="M535,115 L605,88" />
              <path class="g-edge" d="M725,85 L755,135" />
              <path class="g-edge" d="M535,185 L755,155" />
              <path class="g-edge" d="M535,250 L755,165" />

              <text class="g-edge-text" x="320" y="74">shipping</text>
              <text class="g-edge-text" x="308" y="122">reimbursement</text>
              <text class="g-edge-text" x="325" y="184">payment</text>
              <text class="g-edge-text" x="328" y="232">general</text>

              <rect id="node-start" class="g-node" x="20" y="130" width="90" height="40" />
              <text class="g-label" x="65" y="155" text-anchor="middle">START</text>

              <rect id="node-triage" class="g-node" x="175" y="128" width="120" height="44" />
              <text class="g-label" x="235" y="155" text-anchor="middle">triage</text>

              <rect id="node-shipping" class="g-node" x="395" y="30" width="140" height="40" />
              <text class="g-label" x="465" y="55" text-anchor="middle">lookup_shipment</text>

              <rect id="node-reimbursement" class="g-node" x="395" y="95" width="140" height="40" />
              <text class="g-label" x="465" y="120" text-anchor="middle">fetch_guidelines</text>

              <rect id="node-payment" class="g-node" x="395" y="165" width="140" height="40" />
              <text class="g-label" x="465" y="190" text-anchor="middle">supervisor_gate</text>

              <rect id="node-general" class="g-node" x="395" y="230" width="140" height="40" />
              <text class="g-label" x="465" y="255" text-anchor="middle">request_details</text>

              <rect id="node-draft" class="g-node" x="605" y="65" width="120" height="42" />
              <text class="g-label" x="665" y="90" text-anchor="middle">draft_reply</text>

              <rect id="node-end" class="g-node" x="755" y="130" width="60" height="40" />
              <text class="g-label" x="785" y="155" text-anchor="middle">END</text>
            </svg>
          </div>
        </div>

        <div class="box">
          <div class="box-header">
            <h3>Compiled Mermaid Graph</h3>
            <button class="ghost-btn" id="copy-graph-btn" type="button">Copy Mermaid</button>
          </div>
          <pre id="mermaid-output">Loading...</pre>
        </div>
      </section>

      <!-- PANEL 4: LANGSMITH EVALUATION -->
      <section class="panel-view" id="panel-benchmark">
        <div class="box" style="margin-bottom:16px;">
          <div class="box-header">
            <div>
              <h3>LangSmith Triage Benchmark</h3>
              <div class="subtext">Evaluates structured intent classification across 6 labeled regression cases</div>
            </div>
            <button class="action-btn" id="start-eval-btn" type="button">Run Benchmark (6 cases)</button>
          </div>
          <div class="metric-grid" style="margin-bottom:0;">
            <div class="box" style="box-shadow:none; background:var(--surface-2);">
              <div class="metric-name">Accuracy</div>
              <div class="metric-num" id="bm-acc">-</div>
            </div>
            <div class="box" style="box-shadow:none; background:var(--surface-2);">
              <div class="metric-name">Passed</div>
              <div class="metric-num" id="bm-pass">-</div>
            </div>
            <div class="box" style="box-shadow:none; background:var(--surface-2);">
              <div class="metric-name">Avg Latency</div>
              <div class="metric-num" id="bm-lat">-</div>
            </div>
            <div class="box" style="box-shadow:none; background:var(--surface-2);">
              <div class="metric-name">Timestamp</div>
              <div class="metric-num" id="bm-time" style="font-size:1.1rem; padding-top:6px;">Not run</div>
            </div>
          </div>
        </div>

        <div class="box">
          <div class="box-header"><h3>Case-by-Case Breakdown</h3></div>
          <div class="scroll-table">
            <table>
              <thead>
                <tr>
                  <th>Prompt</th>
                  <th>Expected</th>
                  <th>Predicted</th>
                  <th>Urgency / Unit</th>
                  <th>Latency</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody id="bm-rows">
                <tr><td colspan="6" class="subtext">Click "Run Benchmark" to evaluate accuracy.</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- PANEL 5: ORDERS & POLICIES -->
      <section class="panel-view" id="panel-records">
        <div class="even-grid">
          <div class="box">
            <div class="box-header">
              <h3>Order Registry</h3>
              <span class="subtext">Live data queried by Agent & LangGraph</span>
            </div>
            <div class="scroll-table" style="margin-bottom:14px;">
              <table>
                <thead><tr><th>Order ID</th><th>State</th><th>Elapsed Days</th><th>Carrier</th></tr></thead>
                <tbody id="orders-rows"></tbody>
              </table>
            </div>
            <form id="order-upsert-form">
              <div class="pair-row">
                <input id="ord-id" type="text" placeholder="Order ID (e.g. ORD-7804)" required />
                <input id="ord-state" type="text" placeholder="State (e.g. delayed)" required />
              </div>
              <div class="pair-row">
                <input id="ord-days" type="number" min="0" placeholder="Elapsed days (e.g. 14)" required />
                <input id="ord-carrier" type="text" placeholder="Carrier (e.g. BlueDart)" value="BlueDart" required />
              </div>
              <button class="action-btn" type="submit" style="width:100%;">Save Order Record</button>
            </form>
          </div>

          <div class="box">
            <div class="box-header">
              <h3>Indexed Guidelines (Vector Store)</h3>
              <span class="tag ok">all-MiniLM-L6-v2</span>
            </div>
            <div id="guidelines-list"></div>
          </div>
        </div>
      </section>
    </main>
  </div>

  <script>
    const PANEL_INFO = {
      chat: ["Ask AI Chat", "Ask any question and receive instant AI replies with LangGraph memory"],
      metrics: ["Overview Dashboard", "Live metrics, pending human approvals, and recent execution traces"],
      topology: ["LangGraph Workflow", "LangGraph conditional routing and human-in-the-loop topology"],
      benchmark: ["LangSmith Evaluation Suite", "Regression benchmark for structured ticket classification"],
      records: ["Orders & Policies", "Manage live simulated orders and inspect indexed policy chunks"]
    };

    const PRESET_PROMPTS = {
      assistant: [
        "Explain how FastAPI and LangGraph work together simply",
        "Check order ORD-7801 — am I eligible for reimbursement?",
        "Summarize the return guidelines",
        "Give me 3 Python best practices"
      ],
      workflow: [
        "Where is my shipment ORD-7801?",
        "Can I get reimbursed for a late parcel?",
        "My card was charged twice on one order.",
        "Hello there"
      ],
      agent: [
        "Order ORD-7801 hasn't arrived yet. Can I get reimbursed?",
        "Check the status of ORD-7802.",
        "Look up ORD-9999 for me."
      ],
      rag: [
        "My parcel is 12 days late, can I request a reimbursement?",
        "Can I edit my delivery address?",
        "Do you offer gift wrapping?"
      ],
      triage: [
        "My package hasn't arrived and I want my money back.",
        "I noticed a duplicate charge on my statement.",
        "What sizes are available for this item?"
      ],
      tone_chat: [
        "My shipment has not arrived yet.",
        "Can I update my shipping address?"
      ]
    };

    let activeChannel = "assistant";
    let chatSessionId = "session-" + Math.random().toString(36).slice(2, 10);
    let cachedState = null;

    function safeText(val) {
      return String(val ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    }

    function renderFormatted(text) {
      return safeText(text)
        .replace(/^###\s+(.+)$/gm, "<strong style='font-size:1rem;display:block;margin:6px 0 2px;'>$1</strong>")
        .replace(/^##\s+(.+)$/gm, "<strong style='font-size:1.05rem;display:block;margin:8px 0 4px;'>$1</strong>")
        .replace(/^---$/gm, "<hr style='border:0;border-top:1px solid var(--line);margin:8px 0;'>")
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code style='background:var(--surface-2);padding:1px 5px;border-radius:4px;'>$1</code>");
    }

    function openPanel(panelName) {
      document.querySelectorAll(".menu-item").forEach(btn => {
        btn.classList.toggle("selected", btn.dataset.panel === panelName);
      });
      document.querySelectorAll(".panel-view").forEach(sec => {
        sec.classList.toggle("selected", sec.id === "panel-" + panelName);
      });
      const [h, cap] = PANEL_INFO[panelName];
      document.getElementById("panel-heading").textContent = h;
      document.getElementById("panel-caption").textContent = cap;
      if (panelName === "topology") fetchMermaid();
      if (panelName === "metrics" || panelName === "records") syncDashboard();
    }

    document.querySelectorAll(".menu-item").forEach(btn => {
      btn.onclick = () => openPanel(btn.dataset.panel);
    });

    document.getElementById("theme-switch").onclick = () => {
      const root = document.documentElement;
      root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    };

    document.getElementById("sync-btn").onclick = () => syncDashboard();

    function drawBars(elId, title, counts) {
      const container = document.getElementById(elId);
      const peak = Math.max(1, ...Object.values(counts));
      container.innerHTML = `<div class="subtext" style="font-weight:600;">${safeText(title)}</div>` +
        Object.entries(counts).map(([label, val]) => {
          const widthPct = Math.round((val / peak) * 100);
          return `<div>
            <div class="bar-meta"><span>${safeText(label)}</span><span>${val}</span></div>
            <div class="bar-rail"><div class="bar-value" style="width:${widthPct}%"></div></div>
          </div>`;
        }).join("");
    }

    function lightUpBranch(intent) {
      document.querySelectorAll(".g-node").forEach(el => el.classList.remove("lit"));
      const tag = document.getElementById("branch-tag");
      if (!intent || intent === "-") {
        tag.textContent = "Branch: idle";
        return;
      }
      tag.textContent = "Last Branch: " + intent;
      ["node-start", "node-triage", "node-end"].forEach(id => document.getElementById(id)?.classList.add("lit"));
      if (intent === "shipping") {
        document.getElementById("node-shipping")?.classList.add("lit");
        document.getElementById("node-draft")?.classList.add("lit");
      } else if (intent === "reimbursement") {
        document.getElementById("node-reimbursement")?.classList.add("lit");
        document.getElementById("node-draft")?.classList.add("lit");
      } else if (intent === "payment") {
        document.getElementById("node-payment")?.classList.add("lit");
      } else if (intent === "general") {
        document.getElementById("node-general")?.classList.add("lit");
      }
    }

    async function syncDashboard() {
      try {
        const res = await fetch("/api/dashboard");
        const data = await res.json();
        cachedState = data;

        const lsColor = data.langsmith_enabled ? "var(--ok)" : "var(--warn)";
        document.getElementById("ls-status").innerHTML =
          `<span class="led" style="background:${lsColor};"></span>LangSmith: ` +
          (data.langsmith_enabled ? "Tracing On" : "Local Mode");

        document.getElementById("stat-runs").textContent = data.total_runs;
        document.getElementById("stat-errors").textContent = data.error_count + " errors recorded";
        document.getElementById("stat-latency").textContent = data.avg_latency_ms + " ms";
        document.getElementById("stat-pending").textContent = data.pending_approvals.length;
        document.getElementById("stat-assets").textContent =
          data.policies.length + " / " + Object.keys(data.orders).length;

        const badge = document.getElementById("review-badge");
        badge.textContent = data.pending_approvals.length;
        badge.classList.toggle("visible", data.pending_approvals.length > 0);

        drawBars("intent-bars", "Executions by Intent", data.intent_counts);
        drawBars("channel-bars", "Executions by Channel", data.channel_counts);

        const queueEl = document.getElementById("approval-list");
        if (data.pending_approvals.length === 0) {
          queueEl.innerHTML = '<div class="subtext">No tickets awaiting approval. Trigger a payment dispute in LangGraph Support to pause for review.</div>';
        } else {
          queueEl.innerHTML = data.pending_approvals.map(item => `
            <div class="queue-card">
              <div style="display:flex; justify-content:space-between; gap:8px; margin-bottom:6px;">
                <span class="tag warn">Paused · ${safeText(item.thread_id)}</span>
                <span class="subtext">${safeText(item.queued_at)}</span>
              </div>
              <div style="font-size:0.88rem; margin-bottom:8px;">${safeText(item.question)}</div>
              <div style="display:flex; gap:8px;">
                <button class="action-btn ok compact" onclick="decideFromQueue('${safeText(item.thread_id)}', 'yes')">Approve (yes)</button>
                <button class="action-btn danger compact" onclick="decideFromQueue('${safeText(item.thread_id)}', 'no')">Reject (no)</button>
              </div>
            </div>
          `).join("");
        }

        const traceBody = document.getElementById("trace-rows");
        if (data.activity_log.length === 0) {
          traceBody.innerHTML = '<tr><td colspan="7" class="subtext">No runs logged yet.</td></tr>';
        } else {
          traceBody.innerHTML = data.activity_log.map((row, i) => {
            const cls = row.outcome === "error" ? "danger" : (row.outcome === "interrupted" ? "warn" : "ok");
            return `<tr class="row-link" onclick="viewTrace(${i})">
              <td>${safeText(row.timestamp)}</td>
              <td><span class="tag">${safeText(row.channel)}</span></td>
              <td>${safeText(row.input)}</td>
              <td>${safeText(row.intent)}</td>
              <td>${safeText(row.thread_ref)}</td>
              <td>${safeText(row.duration_ms)} ms</td>
              <td><span class="tag ${cls}">${safeText(row.outcome)}</span></td>
            </tr>`;
          }).join("");
        }

        document.getElementById("orders-rows").innerHTML = Object.entries(data.orders).map(([id, o]) => `
          <tr>
            <td><strong>${safeText(id)}</strong></td>
            <td><span class="tag">${safeText(o.state)}</span></td>
            <td>${safeText(o.elapsed_days)} days</td>
            <td>${safeText(o.carrier)}</td>
          </tr>
        `).join("");

        document.getElementById("guidelines-list").innerHTML = data.policies.map(p => `
          <div class="queue-card">
            <div style="margin-bottom:4px;"><span class="tag ok">${safeText(p.topic)}</span></div>
            <div class="subtext" style="line-height:1.5;">${safeText(p.content)}</div>
          </div>
        `).join("");

        if (data.last_eval) renderBenchmark(data.last_eval);
      } catch (err) {
        console.error(err);
      }
    }

    function viewTrace(index) {
      if (!cachedState || !cachedState.activity_log[index]) return;
      const entry = cachedState.activity_log[index];
      document.getElementById("latency-tag").textContent = entry.duration_ms + " ms";
      document.getElementById("payload-view").textContent = JSON.stringify(entry, null, 2);
      openPanel("chat");
    }

    async function decideFromQueue(threadId, decision) {
      try {
        const res = await fetch("/support/resume", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ thread_id: threadId, decision })
        });
        if (!res.ok) {
          const err = await res.json();
          alert(err.detail || "Resume failed");
        }
        await syncDashboard();
      } catch (err) {
        alert(err.message);
      }
    }

    async function fetchMermaid() {
      try {
        const res = await fetch("/graph");
        const data = await res.json();
        document.getElementById("mermaid-output").textContent = data.mermaid;
      } catch (err) {
        document.getElementById("mermaid-output").textContent = "Failed to load graph: " + err.message;
      }
    }

    document.getElementById("copy-graph-btn").onclick = async () => {
      await navigator.clipboard.writeText(document.getElementById("mermaid-output").textContent);
      const btn = document.getElementById("copy-graph-btn");
      btn.textContent = "Copied!";
      setTimeout(() => btn.textContent = "Copy Mermaid", 1500);
    };

    const threadBox = document.getElementById("thread-box");
    const sampleStrip = document.getElementById("sample-strip");
    const promptField = document.getElementById("prompt-field");
    const submitBtn = document.getElementById("submit-btn");

    function appendBubble(html, kind = "ai") {
      const node = document.createElement("div");
      node.className = "bubble " + kind;
      node.innerHTML = html;
      threadBox.appendChild(node);
      threadBox.scrollTop = threadBox.scrollHeight;
      return node;
    }

    function populateSamples() {
      sampleStrip.innerHTML = "";
      for (const sample of PRESET_PROMPTS[activeChannel]) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "prompt-chip";
        chip.textContent = sample;
        chip.onclick = () => { promptField.value = sample; dispatchPrompt(sample); };
        sampleStrip.appendChild(chip);
      }
    }

    document.querySelectorAll(".channel-pill").forEach(pill => {
      pill.onclick = () => {
        document.querySelectorAll(".channel-pill").forEach(el => el.classList.remove("selected"));
        pill.classList.add("selected");
        activeChannel = pill.dataset.channel;
        document.getElementById("tone-inputs").style.display = activeChannel === "tone_chat" ? "grid" : "none";
        populateSamples();
      };
    });

    document.getElementById("reset-session-btn").onclick = () => {
      chatSessionId = "session-" + Math.random().toString(36).slice(2, 10);
      threadBox.innerHTML = '<div class="bubble ai">Started a fresh conversation. Ask any question below!</div>';
    };

    document.getElementById("wipe-log-btn").onclick = () => {
      threadBox.innerHTML = '<div class="bubble ai">Display cleared. Enter a prompt below.</div>';
    };

    async function resumeInlineFlow(threadId, decision, hostBubble) {
      hostBubble.querySelectorAll("button").forEach(b => b.disabled = true);
      const started = performance.now();
      const res = await fetch("/support/resume", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ thread_id: threadId, decision })
      });
      const data = await res.json();
      const elapsed = Math.round(performance.now() - started);
      document.getElementById("latency-tag").textContent = elapsed + " ms";
      document.getElementById("payload-view").textContent = JSON.stringify(data, null, 2);
      appendBubble(`<span class="tag ok">Resumed: ${safeText(decision)}</span>\n${safeText(data.response)}`);
      syncDashboard();
    }

    async function dispatchPrompt(text) {
      if (!text.trim()) return;
      appendBubble(safeText(text), "human");
      promptField.value = "";
      submitBtn.disabled = true;
      const pendingBubble = appendBubble("Thinking...");
      const started = performance.now();

      try {
        let endpoint = "/ask";
        let body = { question: text, session_id: chatSessionId };
        if (activeChannel === "workflow") { endpoint = "/support"; body = { question: text }; }
        else if (activeChannel === "agent") { endpoint = "/agent"; body = { question: text }; }
        else if (activeChannel === "rag") { endpoint = "/rag"; body = { question: text }; }
        else if (activeChannel === "triage") { endpoint = "/classify"; body = { text }; }
        else if (activeChannel === "tone_chat") {
          endpoint = "/chat";
          body = {
            question: text,
            role: document.getElementById("persona-field").value || "customer operations specialist",
            tone: document.getElementById("style-field").value || "clear and empathetic"
          };
        }

        const res = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body)
        });
        const data = await res.json();
        const elapsed = Math.round(performance.now() - started);
        document.getElementById("latency-tag").textContent = elapsed + " ms";
        document.getElementById("payload-view").textContent = JSON.stringify(data, null, 2);

        if (!res.ok) throw new Error(data.detail || "Request failed");

        if (activeChannel === "assistant") {
          pendingBubble.innerHTML = renderFormatted(data.answer);
        } else if (activeChannel === "workflow") {
          lightUpBranch(data.intent);
          if (data.status === "interrupted") {
            const promptMsg = data.interrupt?.[0]?.value?.prompt || "Approve escalation?";
            pendingBubble.innerHTML =
              `<div style="margin-bottom:6px;"><span class="tag warn">Approval Required · ${safeText(data.thread_id)}</span> <span class="tag">${safeText(data.intent)}</span></div>` +
              `<div>${safeText(promptMsg)}</div>` +
              `<div style="display:flex; gap:8px; margin-top:8px;">` +
                `<button type="button" class="action-btn ok compact">Approve (yes)</button>` +
                `<button type="button" class="action-btn danger compact">Reject (no)</button>` +
              `</div>`;
            const [yesBtn, noBtn] = pendingBubble.querySelectorAll("button");
            yesBtn.onclick = () => resumeInlineFlow(data.thread_id, "yes", pendingBubble);
            noBtn.onclick = () => resumeInlineFlow(data.thread_id, "no", pendingBubble);
          } else {
            pendingBubble.innerHTML =
              `<div style="margin-bottom:6px;"><span class="tag ok">${safeText(data.intent)}</span> <span class="tag">${safeText(data.thread_id)}</span></div>` +
              renderFormatted(data.response);
          }
        } else if (activeChannel === "triage") {
          pendingBubble.innerHTML =
            `<span class="tag ok">${safeText(data.intent)}</span> ` +
            `<span class="tag warn">${safeText(data.urgency)}</span> ` +
            `<span class="tag">${safeText(data.assigned_unit)}</span>`;
        } else {
          pendingBubble.innerHTML = renderFormatted(data.answer);
        }
      } catch (err) {
        pendingBubble.className = "bubble fail";
        pendingBubble.textContent = "Error: " + err.message;
      } finally {
        submitBtn.disabled = false;
        threadBox.scrollTop = threadBox.scrollHeight;
        syncDashboard();
      }
    }

    document.getElementById("ask-form").onsubmit = (e) => {
      e.preventDefault();
      dispatchPrompt(promptField.value);
    };

    function renderBenchmark(bm) {
      document.getElementById("bm-acc").textContent = bm.accuracy_pct + "%";
      document.getElementById("bm-pass").textContent = `${bm.passed} / ${bm.total}`;
      document.getElementById("bm-lat").textContent = bm.avg_latency_ms + " ms";
      document.getElementById("bm-time").textContent = bm.ran_at;
      document.getElementById("bm-rows").innerHTML = bm.results.map(r => `
        <tr>
          <td>${safeText(r.prompt)}</td>
          <td><span class="tag">${safeText(r.expected)}</span></td>
          <td><span class="tag">${safeText(r.predicted)}</span></td>
          <td>${safeText(r.urgency)} / ${safeText(r.assigned_unit)}</td>
          <td>${safeText(r.latency_ms)} ms</td>
          <td><span class="tag ${r.passed ? "ok" : "danger"}">${r.passed ? "PASS" : "FAIL"}</span></td>
        </tr>
      `).join("");
    }

    document.getElementById("start-eval-btn").onclick = async () => {
      const btn = document.getElementById("start-eval-btn");
      btn.disabled = true;
      btn.textContent = "Running Benchmark...";
      try {
        const res = await fetch("/api/evaluate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({})
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Evaluation failed");
        renderBenchmark(data);
        syncDashboard();
      } catch (err) {
        alert("Evaluation error: " + err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Benchmark (6 cases)";
      }
    };

    document.getElementById("order-upsert-form").onsubmit = async (e) => {
      e.preventDefault();
      const order_id = document.getElementById("ord-id").value.trim().toUpperCase();
      const state = document.getElementById("ord-state").value.trim();
      const elapsed_days = Number(document.getElementById("ord-days").value);
      const carrier = document.getElementById("ord-carrier").value.trim() || "Standard";
      const res = await fetch("/api/orders", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ order_id, state, elapsed_days, carrier })
      });
      if (res.ok) {
        e.target.reset();
        document.getElementById("ord-carrier").value = "BlueDart";
        syncDashboard();
      }
    };

    populateSamples();
    syncDashboard();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def render_workbench():
    """Serve the NexusSupport AI single-page dashboard."""
    return HTMLResponse(content=WORKBENCH_UI)


@app.get("/favicon.ico", include_in_schema=False)
def serve_empty_favicon():
    """Suppress browser 404 logs for /favicon.ico."""
    return Response(status_code=204)


@app.get("/health")
def service_health():
    return {"status": "ok", "model": ACTIVE_LLM_TARGET}


@app.get("/graph")
def export_workflow_mermaid():
    """Return the compiled LangGraph topology as a Mermaid string."""
    return {"mermaid": compile_support_flow().get_graph().draw_mermaid()}


@app.get("/api/dashboard")
def read_dashboard_metrics():
    return METRICS.snapshot()


@app.post("/api/orders")
def save_order_record(payload: OrderRecordPayload):
    key = payload.order_id.strip().upper()
    ORDER_REGISTRY[key] = {
        "state": payload.state.strip(),
        "elapsed_days": payload.elapsed_days,
        "carrier": payload.carrier.strip(),
    }
    return {"order_id": key, "order": ORDER_REGISTRY[key]}


@app.post("/api/evaluate")
def run_triage_benchmark(payload: BenchmarkPayload):
    suite = (
        [case.model_dump() for case in payload.cases]
        if payload.cases
        else BENCHMARK_SUITE
    )
    triage = build_triage_pipeline()
    outcomes = []
    pass_count = 0
    total_ms = 0.0

    for item in suite:
        t0 = time.perf_counter()
        try:
            verdict = triage.invoke(item["prompt"])
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            total_ms += elapsed_ms
            matched = verdict.intent == item["expected"]
            if matched:
                pass_count += 1
            outcomes.append({
                "prompt": item["prompt"],
                "expected": item["expected"],
                "predicted": verdict.intent,
                "urgency": verdict.urgency,
                "assigned_unit": verdict.assigned_unit,
                "latency_ms": elapsed_ms,
                "passed": matched,
            })
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            total_ms += elapsed_ms
            outcomes.append({
                "prompt": item["prompt"],
                "expected": item["expected"],
                "predicted": f"error: {exc}",
                "urgency": "-",
                "assigned_unit": "-",
                "latency_ms": elapsed_ms,
                "passed": False,
            })

    count = len(outcomes)
    report = {
        "ran_at": METRICS.utc_clock(),
        "total": count,
        "passed": pass_count,
        "accuracy_pct": round((pass_count / count) * 100, 1) if count else 0.0,
        "avg_latency_ms": round(total_ms / count, 1) if count else 0.0,
        "results": outcomes,
    }
    METRICS.save_benchmark(report)
    return report


@app.post("/ask")
def ask_endpoint(payload: AskPayload):
    session_ref = payload.session_id or f"session-{uuid.uuid4().hex[:8]}"
    t0 = time.perf_counter()
    try:
        output = run_general_chat(payload.question, session_ref)
        msgs = output.get("messages", [])
        reply_text = normalize_message_content(msgs[-1].content) if msgs else ""
        response_data = {
            "answer": reply_text,
            "session_id": session_ref,
            "steps": [
                {"type": m.type, "content": normalize_message_content(m.content)}
                for m in msgs[-4:]
            ],
        }
        METRICS.log_execution(
            "assistant",
            payload.question,
            "completed",
            (time.perf_counter() - t0) * 1000,
            thread_ref=session_ref,
            payload_snapshot=response_data,
        )
        return response_data
    except Exception as exc:
        METRICS.log_execution(
            "assistant",
            payload.question,
            "error",
            (time.perf_counter() - t0) * 1000,
            thread_ref=session_ref,
            payload_snapshot=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/chat")
def tone_chat_endpoint(payload: ToneChatPayload):
    t0 = time.perf_counter()
    try:
        reply = build_tone_chain().invoke({
            "persona": payload.role,
            "style": payload.tone,
            "inquiry": payload.question,
        })
        response_data = {"answer": reply}
        METRICS.log_execution(
            "tone_chat",
            payload.question,
            "completed",
            (time.perf_counter() - t0) * 1000,
            payload_snapshot=response_data,
        )
        return response_data
    except Exception as exc:
        METRICS.log_execution(
            "tone_chat",
            payload.question,
            "error",
            (time.perf_counter() - t0) * 1000,
            payload_snapshot=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/classify", response_model=SupportClassification)
def classify_endpoint(payload: TriagePayload):
    t0 = time.perf_counter()
    try:
        verdict = build_triage_pipeline().invoke(payload.text)
        METRICS.log_execution(
            "triage",
            payload.text,
            "completed",
            (time.perf_counter() - t0) * 1000,
            intent=verdict.intent,
            payload_snapshot=verdict.model_dump(),
        )
        return verdict
    except Exception as exc:
        METRICS.log_execution(
            "triage",
            payload.text,
            "error",
            (time.perf_counter() - t0) * 1000,
            payload_snapshot=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/rag")
def rag_endpoint(payload: InquiryPayload):
    t0 = time.perf_counter()
    try:
        docs = build_policy_index().invoke(payload.question)
        reply = build_grounded_qa_chain().invoke(payload.question)
        response_data = {
            "answer": reply,
            "sources": [
                {"topic": d.metadata.get("topic"), "content": d.page_content}
                for d in docs
            ],
        }
        METRICS.log_execution(
            "rag",
            payload.question,
            "completed",
            (time.perf_counter() - t0) * 1000,
            payload_snapshot=response_data,
        )
        return response_data
    except Exception as exc:
        METRICS.log_execution(
            "rag",
            payload.question,
            "error",
            (time.perf_counter() - t0) * 1000,
            payload_snapshot=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/agent")
def agent_run_endpoint(payload: InquiryPayload):
    t0 = time.perf_counter()
    try:
        outcome = build_tool_executor().invoke(
            {"messages": [{"role": "user", "content": payload.question}]}
        )
        msgs = outcome.get("messages", [])
        reply_text = normalize_message_content(msgs[-1].content) if msgs else ""
        response_data = {
            "answer": reply_text,
            "steps": [
                {"type": m.type, "content": normalize_message_content(m.content)}
                for m in msgs
            ],
        }
        METRICS.log_execution(
            "agent",
            payload.question,
            "completed",
            (time.perf_counter() - t0) * 1000,
            payload_snapshot=response_data,
        )
        return response_data
    except Exception as exc:
        METRICS.log_execution(
            "agent",
            payload.question,
            "error",
            (time.perf_counter() - t0) * 1000,
            payload_snapshot=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/support")
def support_flow_endpoint(payload: WorkflowPayload):
    thread_ref = payload.thread_id or f"case-{uuid.uuid4().hex[:8]}"
    t0 = time.perf_counter()
    try:
        outcome = run_support_flow(payload.question, thread_ref)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if "__interrupt__" in outcome:
            interrupts = [
                {"id": item.id, "value": item.value}
                for item in outcome["__interrupt__"]
            ]
            response_data = {
                "status": "interrupted",
                "thread_id": thread_ref,
                "intent": outcome.get("intent"),
                "interrupt": interrupts,
            }
            METRICS.queue_approval(
                thread_ref,
                payload.question,
                outcome.get("intent"),
                interrupts[0]["value"].get("prompt", "Approve escalation?"),
            )
            METRICS.log_execution(
                "workflow",
                payload.question,
                "interrupted",
                elapsed_ms,
                intent=outcome.get("intent"),
                thread_ref=thread_ref,
                payload_snapshot=response_data,
            )
            return response_data

        response_data = {
            "status": "completed",
            "thread_id": thread_ref,
            "intent": outcome.get("intent"),
            "response": outcome.get("reply"),
        }
        METRICS.log_execution(
            "workflow",
            payload.question,
            "completed",
            elapsed_ms,
            intent=outcome.get("intent"),
            thread_ref=thread_ref,
            payload_snapshot=response_data,
        )
        return response_data
    except Exception as exc:
        METRICS.log_execution(
            "workflow",
            payload.question,
            "error",
            (time.perf_counter() - t0) * 1000,
            thread_ref=thread_ref,
            payload_snapshot=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/support/resume")
def resume_flow_endpoint(payload: ResumePayload):
    t0 = time.perf_counter()
    try:
        outcome = compile_support_flow().invoke(
            Command(resume=payload.decision),
            {"configurable": {"thread_id": payload.thread_id}},
        )
        METRICS.clear_approval(payload.thread_id)
        response_data = {
            "status": "completed",
            "thread_id": payload.thread_id,
            "intent": outcome.get("intent"),
            "response": outcome.get("reply"),
        }
        METRICS.log_execution(
            "workflow",
            f"resume:{payload.decision}",
            "completed",
            (time.perf_counter() - t0) * 1000,
            intent=outcome.get("intent"),
            thread_ref=payload.thread_id,
            payload_snapshot=response_data,
        )
        return response_data
    except Exception as exc:
        METRICS.log_execution(
            "workflow",
            f"resume:{payload.decision}",
            "error",
            (time.perf_counter() - t0) * 1000,
            thread_ref=payload.thread_id,
            payload_snapshot=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc
