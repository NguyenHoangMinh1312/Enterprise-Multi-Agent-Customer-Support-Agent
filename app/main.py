"""FastAPI API: real cloud services, durable conversation, isolated Pinecone memory."""

import json
import logging
import uuid
from pathlib import Path

import rius
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agents.workflow import build
from app.config import settings
from app.db import (
    get_all_orders,
    get_events,
    get_facts,
    get_histories,
    get_policies,
    get_refund_requests,
    init_db,
    save_event,
    save_fact,
    save_message,
)
from app.services.facts import extract_facts
from app.services.guardrails import validate
from app.services.memory import seed_policies, upsert_fact

BASE = Path(__file__).parent
app = FastAPI(title="Enterprise Multi-Agent Support")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")
workflow = None
_checkpoint_context = None


@app.on_event("startup")
def startup():
    global workflow, _checkpoint_context
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required")

    # create the tables and seed the databse with mock data
    init_db()

    # start Rius for observation
    if settings.rius_api_key:
        rius.init(
            api_key=settings.rius_api_key,
            service_name=settings.rius_service_name,
            capture_content=settings.rius_capture_content,
        )

    # start the agent workflow
    _checkpoint_context = PostgresSaver.from_conn_string(settings.database_url)
    checkpointer = _checkpoint_context.__enter__()
    checkpointer.setup()
    workflow = build(checkpointer)

    # Feed the knowledge base from PSQL to Pinecone
    result = seed_policies(get_policies())
    save_event("system", "knowledge_seeded", result)


@app.on_event("shutdown")
def shutdown():
    if _checkpoint_context is not None:
        _checkpoint_context.__exit__(None, None, None)


class ChatRequest(BaseModel):
    """Chat message request"""

    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    """Approval request from HITL operation"""

    thread_id: str
    approved: bool


def view_interrupts(thread_id):
    state = workflow.get_state({"configurable": {"thread_id": thread_id}})
    if state.interrupts:
        return {
            "thread_id": thread_id,
            "status": "approval_required",
            "approval": state.interrupts[0].value,
        }
    return {
        "thread_id": thread_id,
        "status": "completed",
        "answer": state.values.get("answer", "No response available."),
    }


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {})


@app.post("/api/chat")
@rius.observe
def chat(req: ChatRequest):
    thread = req.thread_id or str(uuid.uuid4())
    if req.thread_id:
        state = workflow.get_state({"configurable": {"thread_id": thread}})
        if state.interrupts:
            raise HTTPException(
                409, "Resolve pending human approval before sending another message."
            )
    try:
        validate(req.question)
    except ValueError as e:
        save_event(thread, "guardrail_blocked", {"reason": str(e)})
        return {
            "thread_id": thread,
            "status": "completed",
            "answer": "I cannot help with that request.",
        }
    try:
        # Explicit facts are persisted in Postgres and Pinecone. Do not swallow vector errors.
        facts = extract_facts(req.question)
        for key, value in facts.items():
            upsert_fact(thread, key, value)
            save_fact(thread, key, value)
        save_message(thread, "user", req.question)
        workflow.invoke(
            {"question": req.question, "thread_id": thread},
            config={"configurable": {"thread_id": thread}},
        )
        result = view_interrupts(thread)
        if result["status"] == "completed":
            save_message(thread, "assistant", result["answer"])
        return result
    except Exception as e:
        logging.getLogger(__name__).exception("Chat workflow failed")
        save_event(
            thread, "error", {"error_type": type(e).__name__, "message": str(e)[:300]}
        )
        raise HTTPException(
            500, "Workflow failed; inspect server logs and /api/events/{thread_id}."
        )


@app.post("/api/approve")
@rius.observe
def approve(req: ApprovalRequest):
    state = workflow.get_state({"configurable": {"thread_id": req.thread_id}})
    if not state.interrupts:
        raise HTTPException(409, "No pending approval for this case")
    try:
        workflow.invoke(
            Command(resume={"approved": req.approved}),
            config={"configurable": {"thread_id": req.thread_id}},
        )
    except Exception:
        logging.getLogger(__name__).exception("Approval workflow failed")
        raise HTTPException(500, "Approval failed; inspect server logs.")
    result = view_interrupts(req.thread_id)
    if result["status"] == "completed":
        save_message(req.thread_id, "assistant", result["answer"])
    return result


@app.get("/api/events/{thread_id}")
def events(thread_id: str):
    events = get_events(thread_id)
    return [
        {
            "kind": e["kind"],
            "detail": e["detail"],
            "created_at": e["created_at"].isoformat(),
        }
        for e in events
    ]


@app.get("/api/health")
def health():
    return {
        "ok": workflow is not None,
        "index": settings.pinecone_index,
        "semantic_memory_namespace": "customer-memory",
    }


@app.get("/api/knowledge")
def knowledge():
    return {
        "documents": [{"id": d["id"], "title": d["title"]} for d in get_policies()],
        "source": "pinecone",
    }


@app.get("/api/orders")
def orders():
    # Local teaching dashboard only: protect this endpoint before internet deployment.
    rows = get_all_orders()
    return {"orders": [dict(r, amount=float(r["amount"])) for r in rows]}


@app.get("/api/history/{thread_id}")
def conversation_history(thread_id: str):
    return get_histories(thread_id)


@app.get("/api/memory/{thread_id}")
def memory_info(thread_id: str):
    # Never expose this unauthenticated in public deployments.
    return {
        "thread_id": thread_id,
        "facts": get_facts(thread_id),
        "namespace": "customer-memory",
        "index": settings.pinecone_index,
    }


@app.get("/api/refund-requests/{thread_id}")
def refund_requests(thread_id: str):
    # Development-only: do not expose this endpoint without authentication.
    rows = get_refund_requests(thread_id)
    return [
        {
            "id": str(r["id"]),
            "order_id": r["order_id"],
            "decision": r["decision"],
            "amount": float(r["amount"]),
            "created_at": r["created_at"].isoformat(),
            "decided_at": r["decided_at"].isoformat() if r["decided_at"] else None,
        }
        for r in rows
    ]
