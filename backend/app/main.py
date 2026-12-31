from __future__ import annotations

import asyncio
import csv
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .dres_client import DresClient
from .gateway import DresGateway, GatewayError
from .metadata import MetadataStore
from .ratelimit import RateLimiter
from .schemas import (
    ImageMetadataResponse,
    LoginRequest,
    LoginResponse,
    SearchRequest,
    SearchResponse,
    SubmitRequest,
    SubmitResponse,
    SubmitTextRequest,
    TaskResponse,
)
from .search import SearchEngine
from .sessions import LocalSession, SessionStore

logger = logging.getLogger("retrieval")

settings = get_settings()
LOGS_DIR = Path(__file__).resolve().parents[2] / "logs"


def _record_submission(entry: dict) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = LOGS_DIR / "submissions_full.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    csv_path = LOGS_DIR / "submissions_report.csv"
    fieldnames = [
        "timestamp",
        "username",
        "task_name",
        "task_group",
        "verdict",
        "query",
        "translated_query",
        "source_mode",
        "submitted_id",
        "dres_media_name",
        "rank",
        "score",
        "top_10_ids",
        "message",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        row = {k: entry.get(k, "") for k in fieldnames}
        row["top_10_ids"] = " | ".join(entry.get("top_ids", [])[:10])
        writer.writerow(row)


class _TaskCache:
    def __init__(self, ttl_s: float = 2.0):
        self._ttl = ttl_s
        self._value: TaskResponse | None = None
        self._expires_at = 0.0

    def get(self) -> TaskResponse | None:
        if time.time() < self._expires_at:
            return self._value
        return None

    def set(self, value: TaskResponse) -> None:
        self._value = value
        self._expires_at = time.time() + self._ttl


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.using_default_secret:
        logger.warning(
            "SESSION_SECRET is using the insecure dev default; set it via env in production."
        )
    app.state.metadata_store = MetadataStore(settings.metadata_path)
    app.state.search_engine = SearchEngine(settings, app.state.metadata_store)
    app.state.dres_client = DresClient(settings)
    app.state.gateway = DresGateway(
        settings, app.state.dres_client, SessionStore(settings)
    )
    app.state.search_limiter = RateLimiter(settings.rate_limit_per_min)
    app.state.submit_limiter = RateLimiter(settings.rate_limit_per_min)
    app.state.task_cache = _TaskCache()
    app.state.last_searches = {}
    app.state.ready = True
    logger.info("Loaded index with %d images", app.state.search_engine.num_images)
    yield
    await app.state.dres_client.aclose()


app = FastAPI(title="Castle5000 Retrieval", lifespan=lifespan)


def _error(code: str, message: str, status_code: int) -> JSONResponse:
    return JSONResponse({"code": code, "message": message}, status_code=status_code)


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    return _error("invalid_request", "Dữ liệu gửi lên không hợp lệ", 422)


@app.exception_handler(GatewayError)
async def on_gateway_error(request: Request, exc: GatewayError):
    return _error(exc.code, exc.message, exc.status)


@app.exception_handler(HTTPException)
async def on_http_exception(request: Request, exc: HTTPException):
    detail = exc.detail
    if isinstance(detail, dict) and "code" in detail:
        return _error(detail["code"], detail["message"], exc.status_code)
    return _error("error", str(detail), exc.status_code)


def _cookie(request: Request) -> str | None:
    return request.cookies.get(settings.session_cookie_name)


def _require_session(request: Request) -> LocalSession:
    return request.app.state.gateway.require_session(_cookie(request))


@app.get("/health")
async def health(request: Request):
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(503, {"code": "not_ready", "message": "Đang nạp index"})
    return {"status": "ok", "images": request.app.state.search_engine.num_images}


@app.post("/api/login", response_model=LoginResponse)
async def login(req: LoginRequest, request: Request, response: Response):
    cookie_value, session = await request.app.state.gateway.login(req.username, req.password)
    response.set_cookie(
        settings.session_cookie_name,
        cookie_value,
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite="lax",
        max_age=settings.session_max_age_s,
    )
    return LoginResponse(username=session.username, role=session.role)


@app.get("/api/me", response_model=LoginResponse)
async def me(request: Request):
    session = _require_session(request)
    return LoginResponse(username=session.username, role=session.role)


@app.post("/api/logout")
async def logout(request: Request, response: Response):
    await request.app.state.gateway.logout(_cookie(request))
    response.delete_cookie(settings.session_cookie_name)
    return {"status": "ok", "description": "logged out"}


@app.post("/api/search", response_model=SearchResponse)
async def search(req: SearchRequest, request: Request):
    session = _require_session(request)

    if not request.app.state.search_limiter.allow(session.username):
        raise HTTPException(
            429, {"code": "rate_limited", "message": "Tìm kiếm quá nhanh, vui lòng chờ"}
        )

    engine: SearchEngine = request.app.state.search_engine
    results, took_ms, translated_query = await engine.search_with_meta(req.query, req.k)

    request.app.state.last_searches[session.username] = {
        "query": req.query,
        "translated_query": translated_query,
        "source_mode": "search",
        "results": results,
    }

    return SearchResponse(
        results=[
            {"id": r["id"], "score": r["score"], "thumb": f"/thumbs/{r['id']}"}
            for r in results
        ],
        took_ms=took_ms,
        translated_query=translated_query,
    )


@app.get("/api/similar/{image_id}", response_model=SearchResponse)
async def similar_images(image_id: str, request: Request, k: int = 60):
    session = _require_session(request)
    engine: SearchEngine = request.app.state.search_engine
    if not engine.has_id(image_id):
        raise HTTPException(404, {"code": "not_found", "message": "Không có ảnh này"})
    t0 = time.perf_counter()
    results = await asyncio.to_thread(engine.similar_by_id, image_id, min(k, settings.max_k))
    took_ms = int((time.perf_counter() - t0) * 1000)

    prev_ctx = request.app.state.last_searches.get(session.username, {})
    request.app.state.last_searches[session.username] = {
        "query": prev_ctx.get("query", f"similar:{image_id}"),
        "translated_query": prev_ctx.get("translated_query", ""),
        "source_mode": "similar",
        "results": results,
    }

    return SearchResponse(
        results=[
            {"id": r["id"], "score": r["score"], "thumb": f"/thumbs/{r['id']}"}
            for r in results
        ],
        took_ms=took_ms,
        translated_query=f"Ảnh tương tự: {image_id}",
    )


@app.get("/api/neighbors/{image_id}", response_model=SearchResponse)
async def neighbor_images(image_id: str, request: Request, radius: int = 18):
    session = _require_session(request)
    engine: SearchEngine = request.app.state.search_engine
    if not engine.has_id(image_id):
        raise HTTPException(404, {"code": "not_found", "message": "Không có ảnh này"})
    t0 = time.perf_counter()
    results = await asyncio.to_thread(engine.temporal_neighbors, image_id, min(radius, 40))
    took_ms = int((time.perf_counter() - t0) * 1000)

    prev_ctx = request.app.state.last_searches.get(session.username, {})
    request.app.state.last_searches[session.username] = {
        "query": prev_ctx.get("query", f"neighbors:{image_id}"),
        "translated_query": prev_ctx.get("translated_query", ""),
        "source_mode": "neighbors",
        "results": results,
    }

    return SearchResponse(
        results=[
            {"id": r["id"], "score": r["score"], "thumb": f"/thumbs/{r['id']}"}
            for r in results
        ],
        took_ms=took_ms,
        translated_query=f"Chuỗi thời gian quanh: {image_id}",
    )


@app.get("/api/task", response_model=TaskResponse)
async def get_task(request: Request):
    _require_session(request)

    if not settings.dres_evaluation_id:
        return TaskResponse(running=False)

    cached = request.app.state.task_cache.get()
    if cached is not None:
        return cached

    task, server_time_ms = await request.app.state.gateway.current_task(_cookie(request))

    if task is None:
        result = TaskResponse(running=False, server_time_ms=server_time_ms)
    else:
        result = TaskResponse(
            running=True,
            name=task.name,
            task_group=task.task_group,
            task_type=task.task_type,
            duration_s=task.duration_s,
            server_time_ms=server_time_ms,
        )
    request.app.state.task_cache.set(result)
    return result


@app.post("/api/submit", response_model=SubmitResponse)
async def submit(req: SubmitRequest, request: Request):
    session = _require_session(request)

    if not request.app.state.submit_limiter.allow(session.username):
        raise HTTPException(
            429, {"code": "rate_limited", "message": "Submit quá nhanh, vui lòng chờ"}
        )

    engine: SearchEngine = request.app.state.search_engine
    if not engine.has_id(req.id):
        raise HTTPException(
            400, {"code": "unknown_id", "message": "ID ảnh không hợp lệ"}
        )

    verdict, message = await request.app.state.gateway.submit(_cookie(request), req.id)

    last_ctx = request.app.state.last_searches.get(session.username, {})
    last_results = last_ctx.get("results", [])
    top_ids = req.top_ids or [r["id"] for r in last_results]
    rank = req.rank
    score = req.score
    if rank is None and req.id in top_ids:
        rank = top_ids.index(req.id) + 1
    if score is None:
        matched = next((r["score"] for r in last_results if r["id"] == req.id), None)
        score = round(float(matched), 4) if matched is not None else None

    cached_task = request.app.state.task_cache.get()
    _record_submission({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "username": session.username,
        "task_name": cached_task.name if cached_task and cached_task.running else "",
        "task_group": cached_task.task_group if cached_task and cached_task.running else "KIS",
        "verdict": verdict,
        "query": req.query or last_ctx.get("query", ""),
        "translated_query": req.translated_query or last_ctx.get("translated_query", ""),
        "source_mode": req.source_mode or last_ctx.get("source_mode", "search"),
        "submitted_id": req.id,
        "dres_media_name": f"day1_Kitchen_{Path(req.id).stem}",
        "rank": rank if rank is not None else "N/A",
        "score": score if score is not None else "",
        "top_ids": top_ids,
        "message": message,
    })

    return SubmitResponse(verdict=verdict, message=message)


@app.post("/api/submit-text", response_model=SubmitResponse)
async def submit_text(req: SubmitTextRequest, request: Request):
    session = _require_session(request)

    if not request.app.state.submit_limiter.allow(session.username):
        raise HTTPException(
            429,
            {
                "code": "rate_limited",
                "message": "Submit quá nhanh, vui lòng chờ",
            },
        )

    text = req.text.strip()
    if not text:
        raise HTTPException(
            400,
            {
                "code": "empty_answer",
                "message": "Câu trả lời không được để trống",
            },
        )

    verdict, message = await request.app.state.gateway.submit_text(
        _cookie(request),
        text,
    )

    last_ctx = request.app.state.last_searches.get(session.username, {})
    top_ids = req.top_ids or [r["id"] for r in last_ctx.get("results", [])]
    cached_task = request.app.state.task_cache.get()
    _record_submission({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "username": session.username,
        "task_name": cached_task.name if cached_task and cached_task.running else "",
        "task_group": cached_task.task_group if cached_task and cached_task.running else "QA",
        "verdict": verdict,
        "query": req.query or last_ctx.get("query", ""),
        "translated_query": req.translated_query or last_ctx.get("translated_query", ""),
        "source_mode": "qa_text",
        "submitted_id": text,
        "dres_media_name": req.reference_id or "",
        "rank": req.rank if req.rank is not None else "",
        "score": "",
        "top_ids": top_ids,
        "message": message,
    })

    return SubmitResponse(verdict=verdict, message=message)


@app.get("/api/logs/csv")
async def download_logs_csv(request: Request):
    _require_session(request)
    csv_path = LOGS_DIR / "submissions_report.csv"
    if not csv_path.exists():
        raise HTTPException(404, {"code": "no_logs", "message": "Chưa có dữ liệu nộp bài"})
    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename="castle5000_submissions_report.csv",
    )


@app.get("/api/metadata/{image_id}", response_model=ImageMetadataResponse)
async def get_metadata(image_id: str, request: Request):
    _require_session(request)
    engine: SearchEngine = request.app.state.search_engine
    if not engine.has_id(image_id):
        raise HTTPException(404, {"code": "not_found", "message": "Không có ảnh này"})
    store: MetadataStore = request.app.state.metadata_store
    meta = store.get(image_id)
    if meta is None:
        raise HTTPException(404, {"code": "no_metadata", "message": "Không có metadata cho ảnh này"})
    return ImageMetadataResponse(
        owner=meta.owner,
        day=meta.day,
        hour=meta.hour,
        frame=meta.frame,
        classes=meta.classes,
        class_count=meta.class_count,
        description=meta.description,
    )


@app.get("/images/{image_id}")
async def get_image(image_id: str, request: Request):
    _require_session(request)
    engine: SearchEngine = request.app.state.search_engine
    if not engine.has_id(image_id):
        raise HTTPException(404, {"code": "not_found", "message": "Không có ảnh này"})
    path = settings.images_dir / image_id
    if not path.exists():
        raise HTTPException(404, {"code": "not_found", "message": "Không có ảnh này"})
    return FileResponse(path, media_type="image/jpeg")


@app.get("/thumbs/{image_id}")
async def get_thumb(image_id: str, request: Request):
    _require_session(request)
    engine: SearchEngine = request.app.state.search_engine
    if not engine.has_id(image_id):
        raise HTTPException(404, {"code": "not_found", "message": "Không có ảnh này"})
    path = settings.thumbs_dir / image_id
    if not path.exists():
        raise HTTPException(404, {"code": "not_found", "message": "Không có ảnh này"})
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=604800"})


_frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
if _frontend_dir.exists():
    app.mount("/", StaticFiles(directory=_frontend_dir, html=True), name="frontend")