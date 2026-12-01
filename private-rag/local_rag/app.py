import asyncio
from contextlib import asynccontextmanager
import json
import queue
import re
import threading
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import AppError, Config
from .documents import SUPPORTED_EXTENSIONS
from .service import Service


ROOT = Path(__file__).resolve().parent.parent


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1600)


def create_app(config=None, *, service=None):
    config = config or Config.from_environment()

    @asynccontextmanager
    async def lifespan(app):
        app.state.service = service or Service(config)
        yield
        app.state.service.close()

    app = FastAPI(title="Local Library", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    @app.middleware("http")
    async def local_boundary(request: Request, call_next):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if request.headers.get("x-local-rag") != "1" or (origin and urlsplit(origin).netloc != request.headers.get("host")):
                return JSONResponse({"detail": "Only requests from this local app are accepted."}, status_code=403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; font-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(AppError)
    async def handle_app_error(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    def svc(request):
        return request.app.state.service

    @app.get("/")
    def home():
        return FileResponse(ROOT / "local_rag/static/index.html")

    app.mount("/static", StaticFiles(directory=ROOT / "local_rag/static"), name="static")

    @app.get("/api/status")
    def status(request: Request):
        return svc(request).status()

    @app.get("/api/chats")
    def chats(request: Request):
        return svc(request).store.chats()

    @app.post("/api/chats")
    def new_chat(request: Request):
        return svc(request).store.new_chat()

    @app.get("/api/chats/{chat_id}")
    def get_chat(chat_id: str, request: Request):
        chat = svc(request).store.chat(chat_id)
        if not chat:
            raise HTTPException(404, "Conversation not found")
        return chat

    @app.delete("/api/chats/{chat_id}")
    def delete_chat(chat_id: str, request: Request):
        if chat_id in svc(request).runs:
            raise AppError("Stop this response before deleting the conversation.")
        svc(request).store.delete_chat(chat_id)
        return {"ok": True}

    @app.post("/api/chats/{chat_id}/cancel")
    def cancel_chat(chat_id: str, request: Request):
        svc(request).cancel(chat_id)
        return {"ok": True}

    @app.post("/api/chats/{chat_id}/messages")
    async def chat_message(chat_id: str, body: ChatRequest, request: Request):
        question = body.question.strip()
        if not question:
            raise HTTPException(422, "Enter a question first")
        service = svc(request)
        history, cancel = await asyncio.to_thread(service.prepare_chat, chat_id, question)
        events = queue.Queue()
        sentinel = object()
        def generate():
            try:
                for event in service.chat_events(chat_id, question, history, cancel):
                    events.put(event)
            finally:
                service.release_run(chat_id)
                events.put(sentinel)
        threading.Thread(target=generate, name="local-chat", daemon=True).start()
        async def stream():
            try:
                while True:
                    event = await asyncio.to_thread(events.get)
                    if event is sentinel:
                        break
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            finally:
                cancel.set()
        return StreamingResponse(stream(), media_type="application/x-ndjson")

    @app.post("/api/documents")
    async def import_documents(request: Request, files: list[UploadFile] = File(...)):
        if not 1 <= len(files) <= 30:
            raise HTTPException(422, "Import between 1 and 30 documents at a time.")
        contents = []
        total = 0
        for upload in files:
            name = re.sub(r"[\x00-\x1f]", "", Path((upload.filename or "document").replace("\\", "/")).name)[:180]
            if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise HTTPException(422, f"Unsupported document format: {name}")
            content = await upload.read(config.max_file_bytes + 1)
            await upload.close()
            total += len(content)
            if not content or len(content) > config.max_file_bytes or total > 200 * 1024 * 1024:
                raise HTTPException(422, "Each file must contain data and be under 100 MB; import at most 200 MB at a time.")
            contents.append((name, content))
        return await asyncio.to_thread(svc(request).enqueue_import, contents)

    @app.post("/api/examples")
    def load_examples(request: Request):
        return svc(request).enqueue_import([(p.name, p.read_bytes()) for p in sorted((ROOT / "examples").iterdir()) if p.suffix.lower() in SUPPORTED_EXTENSIONS], example=True)

    @app.post("/api/documents/{doc_id}/reindex")
    def reindex_document(doc_id: str, request: Request):
        service = svc(request)
        if not service.operation_lock.acquire(blocking=False):
            raise AppError("Wait for the current import or response to finish before reindexing a document.")
        try:
            row = service.store.document_original(doc_id)
            if not row:
                raise HTTPException(404, "Document not found")
            if row["status"] not in {"reindex", "error"}:
                raise AppError("This document is already indexed or being indexed.")
            try:
                content = (service.store.originals / row["storage_name"]).read_bytes()
            except OSError as exc:
                raise AppError("The stored original could not be opened. Import the original file again.") from exc
            return service.enqueue_import([(row["name"], content)], reindex_id=doc_id)
        finally:
            service.operation_lock.release()

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str, request: Request):
        service = svc(request)
        if not service.operation_lock.acquire(blocking=False):
            raise AppError("Wait for the current import or response to finish before removing a document.")
        try:
            if not service.store.delete_document(doc_id):
                raise HTTPException(404, "Document not found")
        finally:
            service.operation_lock.release()
        return {"ok": True}

    @app.get("/api/documents/{doc_id}/original")
    def original(doc_id: str, request: Request, inline: bool = False):
        store = svc(request).store
        row = store.document_original(doc_id)
        if not row:
            raise HTTPException(404, "Document not found")
        return FileResponse(store.originals / row["storage_name"], filename=row["name"], content_disposition_type="inline" if inline and row["name"].lower().endswith(".pdf") else "attachment")

    return app


app = create_app()

