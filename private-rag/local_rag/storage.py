import hashlib
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

from qdrant_client import QdrantClient, models

from .chunking import SearchChunk, expanded_excerpt, page_at
from .config import AppError, Config


def now():
    return datetime.now(timezone.utc).isoformat()


def passage_id(document_id, chunk):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk}"))


class Storage:
    COLLECTION = "private_passages"

    def __init__(self, config: Config):
        self.config = config
        config.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.originals = config.data_dir / "documents"
        self.originals.mkdir(exist_ok=True, mode=0o700)
        self.lock = threading.RLock()
        self.sql = sqlite3.connect(config.data_dir / "library.sqlite3", check_same_thread=False)
        self.sql.row_factory = sqlite3.Row
        self.sql.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, pages INTEGER NOT NULL DEFAULT 0,
                chunks INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL,
                error TEXT, warnings TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,
                example INTEGER NOT NULL DEFAULT 0, storage_name TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS document_sections (
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                section_id INTEGER NOT NULL, text TEXT NOT NULL, page_offsets TEXT NOT NULL,
                PRIMARY KEY (document_id, section_id));
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY, chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                role TEXT NOT NULL, content TEXT NOT NULL, sources TEXT NOT NULL DEFAULT '[]',
                trace TEXT NOT NULL DEFAULT '[]', error INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
            UPDATE documents SET status='error', error='Import interrupted. Reindex this document to try again.' WHERE status='indexing';
        """)
        self.sql.commit()
        self.vectors = QdrantClient(path=str(config.data_dir / "vectors"), force_disable_check_same_thread=True, check_compatibility=False)
        if not self.vectors.collection_exists(self.COLLECTION):
            self.vectors.create_collection(self.COLLECTION, vectors_config=models.VectorParams(size=config.dimensions, distance=models.Distance.COSINE))
        dimension = self.vectors.get_collection(self.COLLECTION).config.params.vectors.size
        if dimension != config.dimensions:
            raise AppError("The vector index uses a different embedding size. Restore its original configuration.")

    def close(self):
        with self.lock:
            self.vectors.close()
            self.sql.close()

    def metadata(self, key):
        with self.lock:
            row = self.sql.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
            return row[0] if row else None

    def require_embedding(self, digest: str):
        with self.lock:
            existing = self.metadata("embedding_digest")
            if existing and existing != digest:
                raise AppError("The embedding model has changed since indexing. Restore the previous model or remove and re-import the library before searching.")
            if not existing:
                self.sql.execute("INSERT INTO metadata(key,value) VALUES('embedding_digest',?)", (digest,))
                self.sql.commit()

    def documents(self):
        with self.lock:
            rows = self.sql.execute("SELECT id,name,pages,chunks,status,error,warnings,created_at,example FROM documents ORDER BY created_at DESC").fetchall()
            return [{**dict(r), "warnings": json.loads(r["warnings"]), "example": bool(r["example"])} for r in rows]

    def document_original(self, doc_id):
        with self.lock:
            return self.sql.execute(
                "SELECT name,storage_name,status FROM documents WHERE id=?", (doc_id,)
            ).fetchone()

    def stage_document(self, name: str, content: bytes, example=False, *, reindex_id=None):
        doc_id = hashlib.sha256(content).hexdigest()
        if reindex_id is not None and doc_id != reindex_id:
            raise AppError("The stored file differs from the original. Import the original file again.")
        storage_name = doc_id + ".upload"
        with self.lock:
            existing = self.document_original(doc_id)
            if existing:
                if reindex_id is None or existing["status"] not in {"reindex", "error"}:
                    return doc_id, False
                self._delete_vectors(doc_id)
                self.sql.execute("DELETE FROM document_sections WHERE document_id=?", (doc_id,))
                self.sql.execute("UPDATE documents SET status='indexing',error=NULL WHERE id=?", (doc_id,))
            else:
                if reindex_id is not None:
                    raise AppError("This document is no longer in the library.")
                (self.originals / storage_name).write_bytes(content)
                self.sql.execute("INSERT INTO documents(id,name,status,created_at,example,storage_name) VALUES(?,?,'indexing',?,?,?)", (doc_id, name, now(), int(example), storage_name))
            self.sql.commit()
        return doc_id, True

    def save_sections(self, doc_id, sections):
        with self.lock, self.sql:
            self.sql.executemany("INSERT INTO document_sections VALUES(?,?,?,?)",
                                 ((doc_id, index, section.text, json.dumps(section.page_offsets)) for index, section in enumerate(sections)))

    def upsert_passages(self, doc_id, name, start, passages, vectors):
        points = []
        for chunk_index, (passage, vector) in enumerate(zip(passages, vectors, strict=True), start):
            if isinstance(passage, SearchChunk):
                section = passage.section
                page, page_end = section.pages(passage.start, passage.end)
                payload = {
                    "page": page,
                    "page_end": page_end,
                    "kind": section.kind,
                    "heading": section.heading,
                    "section_id": passage.section_id,
                    "start": passage.start,
                    "end": passage.end,
                    "section_length": len(section.text),
                }
            else:
                payload = {"page": passage.page, "kind": passage.kind}
            payload.update(document_id=doc_id, name=name, text=passage.text, chunk=chunk_index)
            point_id = passage_id(doc_id, chunk_index)
            points.append(models.PointStruct(id=point_id, vector=vector, payload=payload))
        with self.lock:
            self.vectors.upsert(self.COLLECTION, points=points)

    def expand_passage(self, hit, *, limit):
        with self.lock:
            row = self.sql.execute(
                "SELECT text,page_offsets FROM document_sections WHERE document_id=? AND section_id=?",
                (hit["document_id"], hit.get("section_id")),
            ).fetchone()
        if row is None:
            return None
        section_text, page_offsets = row
        excerpt = expanded_excerpt(section_text, hit["start"], hit["end"], limit)
        if excerpt is None:
            return None
        text, start, end = excerpt
        offsets = tuple(tuple(pair) for pair in json.loads(page_offsets))
        return {"text": text, "page": page_at(offsets, start), "page_end": page_at(offsets, end - 1)}

    def finish_document(self, doc_id, pages, chunks, warnings):
        with self.lock:
            self.sql.execute("UPDATE documents SET status='ready',pages=?,chunks=?,warnings=?,error=NULL WHERE id=?", (pages, chunks, json.dumps(warnings), doc_id))
            self.sql.commit()

    def fail_document(self, doc_id, message):
        with self.lock:
            self._delete_vectors(doc_id)
            self.sql.execute("DELETE FROM document_sections WHERE document_id=?", (doc_id,))
            self.sql.execute("UPDATE documents SET status='error',error=? WHERE id=?", (message, doc_id))
            self.sql.commit()

    def _delete_vectors(self, doc_id):
        self.vectors.delete(self.COLLECTION, points_selector=models.FilterSelector(filter=models.Filter(must=[
            models.FieldCondition(key="document_id", match=models.MatchValue(value=doc_id))
        ])))

    def delete_document(self, doc_id):
        with self.lock:
            row = self.sql.execute("SELECT storage_name FROM documents WHERE id=?", (doc_id,)).fetchone()
            if not row:
                return False
            self._delete_vectors(doc_id)
            self.sql.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            (self.originals / row[0]).unlink(missing_ok=True)
            if not self.sql.execute("SELECT 1 FROM documents LIMIT 1").fetchone():
                self.sql.execute("DELETE FROM metadata WHERE key='embedding_digest'")
            self.sql.commit()
            return True

    def search(self, vector, limit=4):
        with self.lock:
            ready = [r[0] for r in self.sql.execute("SELECT id FROM documents WHERE status='ready'").fetchall()]
            if not ready:
                return []
            hits = self.vectors.query_points(
                self.COLLECTION, query=vector, limit=limit, with_payload=True,
                query_filter=models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchAny(any=ready))]),
            ).points
            return [{**hit.payload, "point_id": str(hit.id), "score": round(hit.score, 4)} for hit in hits]

    def overview_passages(self, document):
        """Read opening, middle, and closing passages from one ready document."""
        count = document["chunks"]
        if not count:
            return []
        last = count - 1
        indices = sorted({0, min(1, last), last // 3, 2 * last // 3, last})
        with self.lock:
            records = self.vectors.retrieve(
                self.COLLECTION, [passage_id(document["id"], index) for index in indices],
                with_payload=True, with_vectors=False,
            )
        return [
            {**record.payload, "point_id": str(record.id), "text": record.payload["text"][:900].strip()}
            for record in sorted(records, key=lambda record: record.payload["chunk"])
        ]

    def new_chat(self):
        chat_id = str(uuid.uuid4())
        timestamp = now()
        with self.lock:
            self.sql.execute("INSERT INTO chats VALUES(?,?,?,?)", (chat_id, "New conversation", timestamp, timestamp))
            self.sql.commit()
        return {"id": chat_id, "title": "New conversation", "created_at": timestamp, "updated_at": timestamp}

    def chats(self):
        with self.lock:
            return [dict(r) for r in self.sql.execute("SELECT * FROM chats ORDER BY updated_at DESC").fetchall()]

    def chat(self, chat_id):
        with self.lock:
            row = self.sql.execute("SELECT * FROM chats WHERE id=?", (chat_id,)).fetchone()
            if not row:
                return None
            messages = [dict(r) for r in self.sql.execute("SELECT * FROM messages WHERE chat_id=? ORDER BY rowid", (chat_id,)).fetchall()]
            for message in messages:
                message["sources"] = json.loads(message["sources"])
                message["trace"] = json.loads(message["trace"])
                message["error"] = bool(message["error"])
            return {**dict(row), "messages": messages}

    def add_message(self, chat_id, role, content, *, sources=None, trace=None, error=False):
        timestamp = now()
        message = {"id": str(uuid.uuid4()), "chat_id": chat_id, "role": role, "content": content, "sources": sources or [], "trace": trace or [], "error": error, "created_at": timestamp}
        with self.lock:
            self.sql.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?,?)", (message["id"], chat_id, role, content, json.dumps(message["sources"], ensure_ascii=False), json.dumps(message["trace"], ensure_ascii=False), int(error), timestamp))
            self.sql.execute("UPDATE chats SET updated_at=? WHERE id=?", (timestamp, chat_id))
            if role == "user":
                self.sql.execute("UPDATE chats SET title=? WHERE id=? AND title='New conversation'", (content.strip().replace("\n", " ")[:60], chat_id))
            self.sql.commit()
        return message

    def delete_chat(self, chat_id):
        with self.lock:
            self.sql.execute("DELETE FROM chats WHERE id=?", (chat_id,))
            self.sql.commit()

