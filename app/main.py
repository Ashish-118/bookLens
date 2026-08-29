import os
import logfire
from dotenv import load_dotenv

load_dotenv()

# Safely initialize Logfire — fallback to local mode if token is missing
logfire_token = os.getenv("LOGFIRE_TOKEN", "").strip()
if logfire_token:
    try:
        logfire.configure(service_name="math-booklens-api", token=logfire_token)
    except Exception:
        logfire.configure(send_to_logfire=False)
else:
    logfire.configure(send_to_logfire=False)

# Safe to import app modules after logfire is initialized
from fastapi import FastAPI, Response, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from app.agents.graph import rag_agent
from app.guardrails import initialize_rails, guard
from app.guardrails.rails import guard_output
from app.ingestion.processor import process_file

from pydantic import BaseModel
from typing import Optional

# Initialize FastAPI
app = FastAPI(title="Math BookLens — AI Mathematical Reasoning API")

# Add CORS Middleware for local frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    initialize_rails()

class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"
    
    
@app.get("/")
def home():
    return {"message": "Math BookLens Mathematical Reasoning API is live."}


@app.get("/graph")
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}
    
    
import json
from fastapi.responses import StreamingResponse

NODE_STAGE_MAP = {
    "planner": "Formulating proof strategy & intent...",
    "retriever": "Fetching textbook chapters from Qdrant...",
    "reranker": "Reranking mathematical context with FlashRank...",
    "responder": "Synthesizing step-by-step mathematical proof...",
    "sympy_verifier": "Executing exact CAS verification in SymPy...",
    "critic_verifier": "Evaluating mathematical soundness & grounding...",
    "formatter": "Formatting KaTeX formulas & proof badges...",
}


@app.post("/query_stream")
def query_stream(request: QueryRequest):
    """
    Streams live node-by-node execution stages and final results using real-time ndjson.
    """
    q = request.q
    thread_id = request.thread_id

    def event_generator():
        try:
            # Stage 1: Input Guardrails
            yield json.dumps({"type": "stage", "text": "Validating input guardrails..."}) + "\n"
            
            rail_fired, rail_response = guard(q)
            if rail_fired:
                logfire.info(f"🛡️ Request blocked by Input Guardrails | thread={thread_id}")
                result_payload = {
                    "type": "result",
                    "question": q,
                    "answer": rail_response,
                    "thought_process": ["Intent: Input Guardrails Fired 🛡️", "Retrieval: Skipped"],
                    "status": "Blocked by guardrails.",
                    "sources": []
                }
                yield json.dumps(result_payload) + "\n"
                return

            initial_state = {
                "messages": [{"role": "user", "content": q}],
                "current_query": q,
                "documents": [],
                "plan": ["Start"],
                "status": "Initializing Graph...",
                "sympy_code": None,
                "sympy_result": None,
                "critique": None,
                "retry_count": 0,
                "is_verified": False,
            }
            config = {"configurable": {"thread_id": thread_id}}

            final_output = {}
            for chunk in rag_agent.stream(initial_state, config=config, stream_mode="updates"):
                for node_name, node_output in chunk.items():
                    if node_name in NODE_STAGE_MAP:
                        yield json.dumps({"type": "stage", "text": NODE_STAGE_MAP[node_name]}) + "\n"
                    if isinstance(node_output, dict):
                        final_output.update(node_output)

            raw_answer = final_output.get("final_answer", "")
            yield json.dumps({"type": "stage", "text": "Verifying output safety & integrity..."}) + "\n"
            output_rail_fired, safe_answer = guard_output(raw_answer)

            result_payload = {
                "type": "result",
                "question": q,
                "answer": safe_answer,
                "thought_process": final_output.get("plan", []),
                "status": final_output.get("status", "Completed"),
                "sources": final_output.get("documents", [])
            }
            yield json.dumps(result_payload) + "\n"

        except Exception as e:
            err_str = str(e)
            logfire.error(f"❌ Backend Streaming Failed: {e}")
            if "429" in err_str or "rate_limit" in err_str.lower():
                user_msg = (
                    "### ⚠️ Engine Capacity Notice\n\n"
                    "The free-tier **Token-Per-Minute (TPM) quota** on the reasoning engine was momentarily reached on Groq.\n\n"
                    "> **Quick Fix:** Please wait 5–10 seconds for the rate-limit window to reset, then retry your mathematical query."
                )
                plan_msg = "Engine Capacity Limit (429 Rate Limit)"
            else:
                user_msg = (
                    f"### ⚠️ Processing Notice\n\n"
                    f"I encountered a temporary issue while verifying this derivation: `{err_str[:120]}`.\n\n"
                    "Please retry your question."
                )
                plan_msg = "Temporary Engine Issue"

            err_payload = {
                "type": "result",
                "question": q,
                "answer": user_msg,
                "thought_process": [plan_msg],
                "status": "rate_limit_handled",
                "sources": []
            }
            yield json.dumps(err_payload) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@app.post("/query")
def query(request: QueryRequest):
    """
    Executes the LangGraph Mathematical Reasoning Pipeline with Memory, SymPy & Guardrails.
    """
    q = request.q
    thread_id = request.thread_id

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph...",
        "sympy_code": None,
        "sympy_result": None,
        "critique": None,
        "retry_count": 0,
        "is_verified": False,
    }
    
    # Configuration for Memory (Thread ID)
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        # Gate 1: NeMo Input Guardrails — blocks off-topic, jailbreaks
        rail_fired, rail_response = guard(q)
        if rail_fired:
            logfire.info(f"🛡️ Request blocked by Input Guardrails | thread={thread_id}")
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Intent: Input Guardrails Fired 🛡️", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": []
            }

        # Gate 2: LangGraph RAG + SymPy + Critic State Machine
        final_output = rag_agent.invoke(initial_state, config=config)
        raw_answer = final_output.get("final_answer", "")

        # Gate 3: NeMo Output Guardrails — verifies final output
        output_rail_fired, safe_answer = guard_output(raw_answer)
        if output_rail_fired:
            logfire.warning(f"🛡️ Output Guardrail altered response | thread={thread_id}")
        
        return {
            "question": q,
            "answer": safe_answer,
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", [])
        }
    except Exception as e:
        err_str = str(e)
        logfire.error(f"❌ Backend Execution Failed: {e}")
        if "429" in err_str or "rate_limit" in err_str.lower():
            user_msg = (
                "### ⚠️ Engine Capacity Notice\n\n"
                "The free-tier **Token-Per-Minute (TPM) quota** on the reasoning engine was momentarily reached on Groq.\n\n"
                "> **Quick Fix:** Please wait 5–10 seconds for the rate-limit window to reset, then retry your mathematical query."
            )
            plan_msg = "Engine Capacity Limit (429 Rate Limit)"
        else:
            user_msg = (
                f"### ⚠️ Processing Notice\n\n"
                f"I encountered a temporary issue while verifying this derivation: `{err_str[:120]}`.\n\n"
                "Please retry your question."
            )
            plan_msg = "Temporary Engine Issue"

        return {
            "question": q,
            "answer": user_msg,
            "thought_process": [plan_msg],
            "status": "rate_limit_handled",
            "sources": []
        }

