"""
Agent 9: MediTwin Orchestrator — with Streaming Support
Port: 8000

New endpoints:
  POST /analyze         — original JSON response (unchanged)
  POST /analyze/stream  — Server-Sent Events (SSE) real-time stream

SSE stream emits:
  data: {"type": "status",   "node": "...", "message": "..."}   ← node started
  data: {"type": "result",   "node": "...", "summary": {...}}    ← node finished with data
  data: {"type": "error",    "node": "...", "message": "..."}   ← node failed
  data: {"type": "complete", "node": "...", "summary": {...}}    ← final node done
  data: {"type": "llm_token","node": "...", "token": "..."}      ← LLM token (if streamed)
  data: {"type": "final",    "data": {...}}                       ← complete JSON result
  data: [DONE]                                                    ← stream end
"""
import os
import sys
import time
import json
import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional, AsyncGenerator

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from streaming_graph import stream_full_analysis
from shared.sse_utils import SSE_HEADERS

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from graph import build_meditwin_graph_with_checkpointer
from agent_callers import (
    PATIENT_CONTEXT_URL, DIAGNOSIS_URL, LAB_ANALYSIS_URL,
    DRUG_SAFETY_URL, IMAGING_TRIAGE_URL, DIGITAL_TWIN_URL,
    CONSENSUS_URL, EXPLANATION_URL,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("meditwin.orchestrator")

_graph = None


# ── Request models ─────────────────────────────────────────────────────────────
class MediTwinRequest(BaseModel):
    patient_id: str
    chief_complaint: str
    fhir_base_url: Optional[str] = "https://hapi.fhir.org/baseR4"
    image_data: Optional[str] = None
    sharp_token: Optional[str] = None


# ── Lifespan ───────────────────────────────────────────────────────────────────
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.memory import MemorySaver

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _graph
    # Prefer POSTGRES_CHECKPOINT_URI, then DATABASE_URL (Replit managed DB)
    db_uri = (
        os.getenv("POSTGRES_CHECKPOINT_URI")
        or os.getenv("DATABASE_URL")
        or "postgresql://postgres:postgres@localhost:5432/meditwin_checkpoints"
    )

    logger.info("MediTwin Orchestrator starting...")
    try:
        async with AsyncPostgresSaver.from_conn_string(db_uri) as checkpointer:
            _graph = await build_meditwin_graph_with_checkpointer(checkpointer)
            logger.info("  ✔  LangGraph StateGraph compiled with PostgreSQL checkpointer + streaming")
            logger.info("  ✔  MediTwin Orchestrator ready on port 5000")
            yield
    except Exception as e:
        logger.warning(f"  ⚠  PostgreSQL checkpointer unavailable ({e}) — falling back to MemorySaver")
        checkpointer = MemorySaver()
        _graph = await build_meditwin_graph_with_checkpointer(checkpointer)
        logger.info("  ✔  LangGraph StateGraph compiled with MemorySaver (no persistence)")
        logger.info("  ✔  MediTwin Orchestrator ready on port 5000")
        yield
    logger.info("  ✔  MediTwin Orchestrator shutdown")


app = FastAPI(
    title="MediTwin AI Orchestrator",
    description=(
        "Multi-agent clinical decision support system with real-time streaming. "
        "Use POST /analyze for full JSON response or POST /analyze/stream for SSE."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Shared: build initial state ────────────────────────────────────────────────
def _build_initial_state(
    patient_id: str,
    chief_complaint: str,
    fhir_base_url: str,
    sharp_token: str,
    image_data: Optional[str],
) -> dict:
    return {
        "patient_id":          patient_id,
        "chief_complaint":     chief_complaint,
        "fhir_base_url":       fhir_base_url,
        "sharp_token":         sharp_token,
        "image_data":          image_data,
        "imaging_available":   bool(image_data),
        "patient_state":       None,
        "diagnosis_output":    None,
        "lab_output":          None,
        "drug_safety_output":  None,
        "imaging_output":      None,
        "digital_twin_output": None,
        "consensus_output":    None,
        "final_output":        None,
        "human_review_required": False,
        "error_log":           [],
    }


def _build_final_response(final_state: dict, patient_id: str, elapsed: float, has_image: bool) -> dict:
    final_output = final_state.get("final_output") or {}
    return {
        "patient_id":        patient_id,
        "analysis_timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds":   elapsed,
        "imaging_performed": has_image,

        "clinician_output":    final_output.get("clinician_output"),
        "patient_output":      final_output.get("patient_output"),
        "risk_attribution":    final_output.get("risk_attribution"),
        "fhir_bundle":         final_output.get("fhir_bundle"),
        "reading_level_check": final_output.get("reading_level_check"),

        "consensus": {
            "status":               final_state.get("consensus_output", {}).get("consensus_status"),
            "aggregate_confidence": final_state.get("consensus_output", {}).get("aggregate_confidence"),
            "human_review_required": final_state.get("human_review_required", False),
            "conflict_count":       final_state.get("consensus_output", {}).get("conflict_count", 0),
            "summary":              final_state.get("consensus_output", {}).get("consensus_summary"),
        },

        "agent_outputs": {
            "diagnosis":    final_state.get("diagnosis_output"),
            "lab":          final_state.get("lab_output"),
            "imaging":      final_state.get("imaging_output"),
            "drug_safety":  final_state.get("drug_safety_output"),
            "digital_twin": final_state.get("digital_twin_output"),
        },

        "error_log":       final_state.get("error_log", []),
        "meditwin_version": "1.1.0",
        "memory_enabled":  True,
    }


# ── POST /analyze — original JSON endpoint (unchanged behavior) ────────────────
@app.post("/analyze")
async def analyze(
    request: MediTwinRequest,
    x_sharp_patient_id:   Optional[str] = Header(None),
    x_sharp_fhir_token:   Optional[str] = Header(None),
    x_sharp_fhir_base_url: Optional[str] = Header(None),
) -> JSONResponse:
    start_time = time.time()

    patient_id    = x_sharp_patient_id    or request.patient_id
    sharp_token   = x_sharp_fhir_token    or request.sharp_token or ""
    fhir_base_url = x_sharp_fhir_base_url or request.fhir_base_url or "https://hapi.fhir.org/baseR4"

    if not patient_id:
        raise HTTPException(status_code=400, detail="patient_id is required")
    if not request.chief_complaint:
        raise HTTPException(status_code=400, detail="chief_complaint is required")

    logger.info(f"Analysis request: patient={patient_id}, imaging={'yes' if request.image_data else 'no'}")

    initial_state = _build_initial_state(
        patient_id, request.chief_complaint, fhir_base_url, sharp_token, request.image_data
    )
    config = {"configurable": {"thread_id": patient_id}}

    try:
        final_state = await _graph.ainvoke(initial_state, config)
    except Exception as e:
        logger.error(f"Graph execution failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"MediTwin analysis failed: {str(e)}")

    elapsed = round(time.time() - start_time, 2)
    logger.info(f"Analysis complete in {elapsed}s")

    if final_state.get("patient_state") is None:
        return JSONResponse(
            status_code=503,
            content={
                "error": "Patient Context Agent failed — cannot retrieve patient data",
                "patient_id": patient_id,
                "suggestion": "Check FHIR server connectivity and patient ID",
                "error_log": final_state.get("error_log", []),
                "elapsed_seconds": elapsed,
            },
        )

    return JSONResponse(content=_build_final_response(
        final_state, patient_id, elapsed, bool(request.image_data)
    ))


# ── Health check ───────────────────────────────────────────────────────────────
AGENT_ENDPOINTS = {
    "patient_context": f"{PATIENT_CONTEXT_URL}/health",
    "diagnosis":       f"{DIAGNOSIS_URL}/health",
    "lab_analysis":    f"{LAB_ANALYSIS_URL}/health",
    "drug_safety":     f"{DRUG_SAFETY_URL}/health",
    "imaging_triage":  f"{IMAGING_TRIAGE_URL}/health",
    "digital_twin":    f"{DIGITAL_TWIN_URL}/health",
    "consensus":       f"{CONSENSUS_URL}/health",
    "explanation":     f"{EXPLANATION_URL}/health",
}

@app.post("/analyze/stream")
async def analyze_stream(
    request: MediTwinRequest,
    x_sharp_patient_id:    Optional[str] = Header(None),
    x_sharp_fhir_token:    Optional[str] = Header(None),
    x_sharp_fhir_base_url: Optional[str] = Header(None),
) -> StreamingResponse:
    
    patient_id    = x_sharp_patient_id    or request.patient_id
    sharp_token   = x_sharp_fhir_token    or request.sharp_token or ""
    fhir_base_url = x_sharp_fhir_base_url or request.fhir_base_url or "https://hapi.fhir.org/baseR4"
    if not patient_id:
        raise HTTPException(status_code=400, detail="patient_id is required")
    if not request.chief_complaint:
        raise HTTPException(status_code=400, detail="chief_complaint is required")
    return StreamingResponse(
        stream_full_analysis(patient_id, request.chief_complaint, fhir_base_url, sharp_token, request.image_data),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )

async def _check_agent(name: str, url: str) -> dict:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(url)
            if r.status_code == 200:
                return {"status": "healthy", "details": r.json()}
            return {"status": "unhealthy", "http_status": r.status_code}
    except Exception as e:
        return {"status": "unreachable", "error": str(e)}


@app.get("/health")
async def health() -> JSONResponse:
    results = await asyncio.gather(*[
        _check_agent(name, url)
        for name, url in AGENT_ENDPOINTS.items()
    ])
    agent_health = dict(zip(AGENT_ENDPOINTS.keys(), results))
    healthy_count = sum(1 for v in agent_health.values() if v["status"] == "healthy")

    checkpointer_status = "unknown"
    try:
        if _graph and hasattr(_graph, "checkpointer"):
            checkpointer_status = "active"
        else:
            checkpointer_status = "not configured"
    except Exception:
        checkpointer_status = "error"

    return JSONResponse(content={
        "status": "healthy" if healthy_count == len(AGENT_ENDPOINTS) else "degraded",
        "orchestrator": "healthy",
        "agents_healthy": healthy_count,
        "agents_total": len(AGENT_ENDPOINTS),
        "agents": agent_health,
        "graph_compiled": _graph is not None,
        "checkpointer": checkpointer_status,
        "memory_enabled": checkpointer_status == "active",
        "streaming_enabled": True,
        "stream_endpoint": "POST /analyze/stream",
        "version": "1.1.0",
    })


from fastapi import Request

@app.get("/.well-known/agent-card.json")
async def agent_card(request: Request):
    base_url = str(request.base_url).rstrip("/").replace("http://", "https://")
    return JSONResponse({
        "name": "MediTwin Orchestrator",
        "description": (
            "Central orchestration agent for MediTwin AI. Accepts a patient ID and chief "
            "complaint, then pipelines 8 specialist agents via a LangGraph StateGraph: "
            "Patient Context → Diagnosis + Lab Analysis + Drug Safety (parallel) → "
            "Imaging Triage (conditional) → Digital Twin → Consensus → Explanation. "
            "Returns a unified clinical report with differential diagnoses, lab insights, "
            "drug safety flags, imaging triage, digital-twin simulation, consensus status, "
            "and dual-audience explanations (clinician + patient). Supports both blocking "
            "JSON (/analyze) and real-time SSE streaming (/analyze/stream). Uses PostgreSQL "
            "checkpointing for per-patient memory with MemorySaver fallback."
        ),
        "version": "1.1.0",
        "url": base_url,
        "provider": {
            "organization": "MediTwin AI",
            "name": "Tayyab Hussain",
            "url": "https://github.com/hssn5667/meditwin-orchestrator"
        },
        "supportedInterfaces": [
            {
                "url": f"{base_url}/analyze",
                "protocolBinding": "HTTP+JSON",
                "protocolVersion": "1.1",
                "description": (
                    "Blocking full-pipeline analysis — runs all 8 agents and returns a "
                    "complete MediTwin report as a single JSON response."
                )
            },
            {
                "url": f"{base_url}/analyze/stream",
                "protocolBinding": "HTTP+SSE",
                "protocolVersion": "1.1",
                "description": (
                    "SSE streaming analysis — emits status/result/error/complete/llm_token/final "
                    "events in real time as each agent node finishes, ending with [DONE]."
                )
            }
        ],
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
            "multiAgentPipeline": True,
            "conditionalBranching": True,
            "persistentMemory": True,
            "fhirOutput": True,
            "dualAudienceExplanation": True
        },
        "defaultInputModes": ["application/json"],
        "defaultOutputModes": ["application/json", "text/event-stream"],
        "skills": [
            {
                "id": "full_clinical_analysis",
                "name": "Full Clinical Analysis (Blocking)",
                "description": (
                    "Runs the complete 8-agent MediTwin pipeline synchronously: fetches and "
                    "normalises FHIR patient data (Patient Context Agent), produces a RAG-based "
                    "differential diagnosis with ICD-10 codes (Diagnosis Agent), interprets lab "
                    "results (Lab Analysis Agent), checks drug interactions and contraindications "
                    "(Drug Safety Agent), conditionally triages imaging if image_data is provided "
                    "(Imaging Triage Agent), simulates disease progression via digital twin "
                    "(Digital Twin Agent), resolves conflicts across all agent outputs into a "
                    "consensus score (Consensus Agent), and generates clinician + patient "
                    "explanations with FHIR Bundle (Explanation Agent). Returns all outputs in "
                    "one JSON response."
                ),
                "tags": ["pipeline", "fhir", "rag", "diagnosis", "lab", "drug-safety",
                         "imaging", "digital-twin", "consensus", "explanation"],
                "inputModes": ["application/json"],
                "outputModes": ["application/json"]
            },
            {
                "id": "stream_clinical_analysis",
                "name": "Stream Clinical Analysis (SSE)",
                "description": (
                    "SSE streaming variant of full_clinical_analysis. Emits ordered events as "
                    "each LangGraph node executes: status (node started), result (node output "
                    "summary), llm_token (per-token output for Explanation Agent), complete "
                    "(final node done with summary), final (complete JSON payload), and [DONE]. "
                    "Allows frontends to render progressive loading states with per-agent "
                    "real-time feedback."
                ),
                "tags": ["sse", "streaming", "pipeline", "real-time", "langgraph"],
                "inputModes": ["application/json"],
                "outputModes": ["text/event-stream"]
            },
            {
                "id": "health_check",
                "name": "Orchestrator Health Check",
                "description": (
                    "Polls all 8 downstream agent /health endpoints in parallel and returns "
                    "an aggregate health report: per-agent status (healthy/unhealthy/unreachable), "
                    "healthy agent count, graph compilation status, checkpointer mode "
                    "(PostgreSQL/MemorySaver), and streaming availability."
                ),
                "tags": ["health", "monitoring", "agents", "status"],
                "inputModes": [],
                "outputModes": ["application/json"]
            }
        ],
        "pipelineConfig": {
            "graphFramework": "LangGraph StateGraph",
            "checkpointer": {
                "primary": "AsyncPostgresSaver (PostgreSQL)",
                "fallback": "MemorySaver (in-process, no persistence)"
            },
            "pipelineNodes": [
                {"step": 1, "agent": "patient_context",  "mode": "sequential", "port": 8001,
                 "description": "FHIR R4 fetch + normalisation — gateway; all other nodes depend on its output"},
                {"step": 2, "agent": "diagnosis",         "mode": "parallel",   "port": 8002,
                 "description": "RAG-based differential diagnosis (ChromaDB + Gemini)"},
                {"step": 2, "agent": "lab_analysis",      "mode": "parallel",   "port": 8003,
                 "description": "Lab result interpretation and anomaly detection"},
                {"step": 2, "agent": "drug_safety",       "mode": "parallel",   "port": 8004,
                 "description": "Drug interaction checks and contraindication flags"},
                {"step": 3, "agent": "imaging_triage",    "mode": "conditional","port": 8005,
                 "description": "Medical image triage — runs only when image_data is present"},
                {"step": 4, "agent": "digital_twin",      "mode": "sequential", "port": 8006,
                 "description": "Disease progression simulation via patient digital twin"},
                {"step": 5, "agent": "consensus",         "mode": "sequential", "port": 8007,
                 "description": "Cross-agent conflict resolution and confidence aggregation"},
                {"step": 6, "agent": "explanation",       "mode": "sequential", "port": 8008,
                 "description": "Dual-audience report generation (clinician + patient) with FHIR Bundle"}
            ],
            "stateBus": [
                "patient_id", "chief_complaint", "fhir_base_url", "sharp_token",
                "image_data", "imaging_available", "patient_state",
                "diagnosis_output", "lab_output", "drug_safety_output",
                "imaging_output", "digital_twin_output", "consensus_output",
                "final_output", "human_review_required", "error_log"
            ],
            "sharpContextHeaders": [
                "X-Sharp-Patient-ID", "X-Sharp-FHIR-Token", "X-Sharp-FHIR-BaseURL"
            ]
        },
        "llmConfig": {
            "provider": "Google Gemini",
            "orchestrationPattern": "LangGraph ainvoke / astream_events v2",
            "streamingEvents": ["status", "result", "error", "complete", "llm_token", "final", "[DONE]"]
        }
    })