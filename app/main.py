import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.db import Database
from app.framework import FrameworkOptions, pipeline
from app.llm_client import LLMClientError, test_connection
from app.test_runner import DEFAULT_BENCHMARK_CASES, run_comparison_suite

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="Token Optimizer Workbench", version="1.0.0")
db = Database()


class ModelCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    provider: str = Field(..., min_length=1, max_length=60)
    base_url: str = Field(..., min_length=4)
    api_key: str = Field(..., min_length=1)
    model_id: str = Field(..., min_length=1)
    input_price_per_1m: float = Field(default=0.0, ge=0.0)
    output_price_per_1m: float = Field(default=0.0, ge=0.0)
    role: str = Field(default="general")
    is_default: bool = False


class ModelUpdate(BaseModel):
    name: str | None = None
    provider: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    model_id: str | None = None
    input_price_per_1m: float | None = Field(default=None, ge=0.0)
    output_price_per_1m: float | None = Field(default=None, ge=0.0)
    role: str | None = None
    is_default: bool | None = None


class ConversationCreate(BaseModel):
    title: str = "New Chat"


class ChatRequest(BaseModel):
    conversation_id: int | None = None
    model_id: int
    cheap_model_id: int | None = None
    message: str = Field(..., min_length=1)
    context: str = ""
    system_prompt: str = ""
    framework_enabled: bool = False
    enable_cache: bool = True
    enable_pruning: bool = True
    enable_token_compression: bool = True
    enable_routing: bool = True
    enable_history_compression: bool = True
    enable_symbolic_offload: bool = True
    enable_template_cache: bool = True
    concise_output: bool = False
    keep_ratio: float = Field(default=0.5, ge=0.1, le=1.0)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class TestCaseInput(BaseModel):
    case_id: str
    category: str = "Custom"
    question: str
    context: str = ""
    expected_answer: str


class TestRunRequest(BaseModel):
    run_name: str = "Automated Comparison"
    model_id: int
    cheap_model_id: int | None = None
    enable_cache: bool = True
    enable_pruning: bool = True
    enable_routing: bool = True
    keep_ratio: float = Field(default=0.5, ge=0.1, le=1.0)
    custom_cases: list[TestCaseInput] | None = None


class AppSettingsUpdate(BaseModel):
    track_cost: bool


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "cache_entries": pipeline.cache.size()}


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    return db.get_settings()


@app.put("/api/settings")
def update_settings(payload: AppSettingsUpdate) -> dict[str, Any]:
    return db.update_settings(payload.model_dump())


# --- Models API ---


@app.get("/api/models")
def list_models() -> list[dict[str, Any]]:
    return db.list_models(include_secret=False)


@app.post("/api/models")
def create_model(payload: ModelCreate) -> dict[str, Any]:
    return db.create_model(payload.model_dump())


@app.put("/api/models/{model_pk}")
def update_model(model_pk: int, payload: ModelUpdate) -> dict[str, Any]:
    updated = db.update_model(model_pk, payload.model_dump(exclude_none=True))
    if not updated:
        raise HTTPException(status_code=404, detail="Model not found")
    return updated


@app.post("/api/models/{model_pk}/default")
def set_default_model(model_pk: int) -> dict[str, Any]:
    updated = db.set_default_model(model_pk)
    if not updated:
        raise HTTPException(status_code=404, detail="Model not found")
    return updated


@app.post("/api/models/{model_pk}/test")
def test_model(model_pk: int) -> dict[str, Any]:
    model_cfg = db.get_model(model_pk, include_secret=True)
    if not model_cfg:
        raise HTTPException(status_code=404, detail="Model not found")
    try:
        return test_connection(model_cfg)
    except LLMClientError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/models/{model_pk}")
def delete_model(model_pk: int) -> dict[str, bool]:
    if not db.delete_model(model_pk):
        raise HTTPException(status_code=404, detail="Model not found")
    return {"deleted": True}


# --- Conversations & Chat API ---


@app.get("/api/conversations")
def list_conversations() -> list[dict[str, Any]]:
    return db.list_conversations()


@app.post("/api/conversations")
def create_conversation(payload: ConversationCreate) -> dict[str, Any]:
    return db.create_conversation(payload.title)


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: int) -> dict[str, bool]:
    if not db.delete_conversation(conv_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": True}


@app.get("/api/conversations/{conv_id}/messages")
def get_messages(conv_id: int) -> list[dict[str, Any]]:
    return db.get_messages(conv_id)


@app.post("/api/chat")
def chat(payload: ChatRequest) -> dict[str, Any]:
    model_cfg = db.get_model(payload.model_id, include_secret=True)
    if not model_cfg:
        raise HTTPException(status_code=404, detail="Selected model not found")

    cheap_cfg = None
    if payload.cheap_model_id:
        cheap_cfg = db.get_model(payload.cheap_model_id, include_secret=True)
    else:
        for m in db.list_models(include_secret=True):
            if m["role"] == "cheap" and m["id"] != model_cfg["id"]:
                cheap_cfg = m
                break

    conv_id = payload.conversation_id
    if conv_id is None:
        conv = db.create_conversation()
        conv_id = conv["id"]

    prior_msgs = db.get_messages(conv_id)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in prior_msgs[-10:]
        if m["role"] in ("user", "assistant")
    ]

    options = FrameworkOptions(
        enabled=payload.framework_enabled,
        enable_cache=payload.enable_cache,
        enable_pruning=payload.enable_pruning,
        enable_token_compression=payload.enable_token_compression,
        enable_routing=payload.enable_routing,
        enable_history_compression=payload.enable_history_compression,
        enable_symbolic_offload=payload.enable_symbolic_offload,
        enable_template_cache=payload.enable_template_cache,
        concise_output=payload.concise_output,
        keep_ratio=payload.keep_ratio,
    )

    try:
        result = pipeline.execute(
            question=payload.message,
            context=payload.context,
            selected_model=model_cfg,
            options=options,
            cheap_model=cheap_cfg,
            history=history,
            concise_qa=False,
            system_prompt=payload.system_prompt,
            temperature=payload.temperature,
            max_tokens=1024,
        )
    except LLMClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    user_msg = db.add_message(
        {
            "conversation_id": conv_id,
            "role": "user",
            "content": payload.message,
            "context_text": payload.context,
        }
    )

    assistant_msg = db.add_message(
        {
            "conversation_id": conv_id,
            "role": "assistant",
            "content": result["answer"],
            "model_id_ref": model_cfg["id"],
            "model_name": result["model_name"],
            "framework_enabled": result["framework_enabled"],
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "total_tokens": result["total_tokens"],
            "raw_prompt_tokens": result["raw_prompt_tokens"],
            "tokens_saved": result["tokens_saved"],
            "cost_usd": result["cost_usd"],
            "cost_saved_usd": result["cost_saved_usd"],
            "latency_ms": result["latency_ms"],
            "tokens_per_sec": result["tokens_per_sec"],
            "cache_hit": result["cache_hit"],
            "route_choice": result["route_choice"],
            "pruned_ratio": result["pruned_ratio"],
            "trace_json": json.dumps(result["trace"]),
        }
    )

    return {
        "conversation_id": conv_id,
        "user_message": user_msg,
        "assistant_message": assistant_msg,
        "trace": result["trace"],
        "stats": db.get_session_stats(conv_id),
    }


@app.get("/api/stats")
def get_stats(conversation_id: int | None = Query(default=None)) -> dict[str, Any]:
    stats = db.get_session_stats(conversation_id)
    stats["cache_entries"] = pipeline.cache.size()
    return stats


@app.post("/api/cache/clear")
def clear_cache() -> dict[str, Any]:
    pipeline.cache.clear()
    if hasattr(pipeline, "template_cache"):
        pipeline.template_cache.clear()
    return {"cleared": True, "cache_entries": 0}


# --- Automated Comparison Tests API ---


@app.get("/api/tests/cases")
def get_default_cases() -> list[dict[str, str]]:
    return DEFAULT_BENCHMARK_CASES


@app.get("/api/tests/runs")
def list_test_runs() -> list[dict[str, Any]]:
    return db.list_test_runs()


@app.get("/api/tests/runs/{run_id}")
def get_test_run(run_id: int) -> dict[str, Any]:
    detail = db.get_test_run_detail(run_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Test run not found")
    return detail


@app.delete("/api/tests/runs/{run_id}")
def delete_test_run(run_id: int) -> dict[str, bool]:
    if not db.delete_test_run(run_id):
        raise HTTPException(status_code=404, detail="Test run not found")
    return {"deleted": True}


@app.post("/api/tests/run")
def execute_test_run(payload: TestRunRequest) -> dict[str, Any]:
    primary_model = db.get_model(payload.model_id, include_secret=True)
    if not primary_model:
        raise HTTPException(status_code=404, detail="Selected model not found")

    cheap_model = None
    if payload.cheap_model_id:
        cheap_model = db.get_model(payload.cheap_model_id, include_secret=True)
    else:
        for m in db.list_models(include_secret=True):
            if m["role"] == "cheap" and m["id"] != primary_model["id"]:
                cheap_model = m
                break

    cases = (
        [c.model_dump() for c in payload.custom_cases]
        if payload.custom_cases
        else DEFAULT_BENCHMARK_CASES
    )
    options = FrameworkOptions(
        enabled=True,
        enable_cache=payload.enable_cache,
        enable_pruning=payload.enable_pruning,
        enable_routing=payload.enable_routing,
        keep_ratio=payload.keep_ratio,
    )

    try:
        return run_comparison_suite(
            db=db,
            pipeline=pipeline,
            primary_model=primary_model,
            cheap_model=cheap_model,
            options=options,
            cases=cases,
            run_name=payload.run_name,
        )
    except LLMClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


# --- Static Frontend ---

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))
