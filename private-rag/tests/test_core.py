import io
import json
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from local_rag.app import create_app
from local_rag.chunking import MAX_TOKENS, MIN_TOKENS, build_index, token_count
from local_rag.config import AppError, Config
from local_rag.documents import Passage, extract_pages, table_blocks
from local_rag.ollama_local import Decision, LocalOllama
from local_rag.service import Service, checked_citations
from local_rag.storage import Storage


class FakeOllama:
    """An explicit test double for orchestration, not a semantic accuracy test."""
    def __init__(self, config, decisions=None):
        self.config = config
        self.decisions = list(decisions or [])
        self.received = []
        self.digest = "test-embedding-version-1"
        self.fail_embedding = False

    def installed_models(self):
        return {m: {"digest": self.digest} for m in [self.config.chat_model, self.config.embedding_model]}

    def require_models(self):
        pass

    def embedding_digest(self):
        return self.digest

    def embed(self, texts, query=False, keep_alive=0):
        if self.fail_embedding:
            raise AppError("Embedding interrupted")
        return [[1.0, 0.0, 0.0] for _ in texts]

    def release_embedding(self):
        pass

    def answer_text(self, messages, cancel, *, think=True):
        return self.decide(messages, cancel, final=True)

    def decide(self, messages, cancel, final=False, search_only=False):
        self.received.append((messages, final))
        if not self.decisions:
            return Decision(action="answer", query="", answer="Keine ausreichenden Angaben.")
        return self.decisions.pop(0)

    def close(self):
        pass


@pytest.fixture
def config(tmp_path):
    return Config(tmp_path / "data", dimensions=3)


def wait_for_import(service, job_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = dict(service.jobs[job_id])
        if job["status"] in {"done", "error"}:
            return job
        time.sleep(.01)
    pytest.fail("Import did not finish")


def flat_embeddings(values):
    return ([1.0, 0.0, 0.0] for _ in values)


def test_chapters_start_new_chunks_but_page_breaks_do_not():
    pages = [Passage(7, "# Backups\n\nDas Team erstellt Sicherungen."),
             Passage(8, "Die Wiederherstellung wird regelmäßig geprüft.\n\n# Zugriff\n\nZugriff haben nur Admins.")]
    sections, chunks = build_index(pages, flat_embeddings)
    first, second = chunks
    assert first.section.pages(first.start, first.end) == (7, 8)
    assert "geprüft" in first.text and "Admins" not in first.text
    assert second.section.heading == "Zugriff"
    assert token_count(first.embedding_text) < MIN_TOKENS


def test_semantic_shift_splits_when_both_blocks_are_large_enough():
    def content(topic, count):
        text = f"{topic} Die Werte werden gemeinsam dokumentiert und regelmäßig geprüft. "
        return text * count

    left, right = content("Sicherung", 47), content("Zugriffsrechte", 47)
    assert MIN_TOKENS <= token_count(left) and MIN_TOKENS <= token_count(right)
    seen = []

    def embed(sentences):
        seen.extend(sentences)
        return ([1., 0., 0.] if s.startswith("Sicherung") else [0., 1., 0.] for s in sentences)

    _, chunks = build_index([Passage(1, (left + right).strip())], embed)
    assert len(chunks) == 2 and seen
    assert "Zugriffsrechte" not in chunks[0].text and chunks[1].text.startswith("Zugriffsrechte")
    assert all(MIN_TOKENS <= token_count(chunk.text) <= MAX_TOKENS for chunk in chunks)


def test_token_budget_applies_to_long_blocks_and_keeps_procedures_intact_when_they_fit():
    long_text = "Die Wiederherstellung wird quartalsweise geprüft. " * 510
    text = "# Richtlinie\n\n" + long_text + "\n\n# Verfahren\n\n1. Datei auswählen.\n\n2. Wiederherstellung bestätigen."
    _, chunks = build_index([Passage(1, text)], flat_embeddings)
    assert len(chunks) > 3
    assert all(token_count(chunk.embedding_text) <= MAX_TOKENS for chunk in chunks)
    assert all(token_count(chunk.text) >= MIN_TOKENS for chunk in chunks[:-1])
    assert sum(chunk.text.count("quartalsweise") for chunk in chunks) == 510
    assert "Datei auswählen" in chunks[-1].text and "bestätigen" in chunks[-1].text


def test_whole_table_is_its_own_chunk_and_overtall_table_keeps_headers():
    normal = "# Messung\n\nDies ist der begleitende Text.\n\n| Leistung | Wert |\n| --- | --- |\n| Ausgang | 5 W |\n| Eingang | 6 W |\n\nWeitere Angaben."
    rows = "\n".join(f"| {i} | Die Messung wird vor und nach dem Betrieb mit mehreren Geräten wiederholt. |" for i in range(175))
    sections, chunks = build_index([Passage(1, normal), Passage(2, "| ID | Beschreibung |\n| --- | --- |\n" + rows, "table")], flat_embeddings)
    small = [c for c in chunks if c.section.kind == "table" and c.section.pages(c.start, c.end)[0] == 1]
    large = [c for c in chunks if c.section.kind == "table" and c.section.pages(c.start, c.end)[0] == 2]
    assert len(small) == 1 and "5 W" in small[0].text and "6 W" in small[0].text
    assert "begleitende" not in small[0].text
    assert len(large) > 1 and all(c.text.startswith("| ID | Beschreibung |") for c in large)
    assert sum(c.text.count("wiederholt.") for c in large) == 175
    assert all(token_count(c.embedding_text) <= MAX_TOKENS for c in large)


def test_scanned_pdf_is_rejected_and_not_fabricated():
    writer = PdfWriter(); writer.add_blank_page(300, 300)
    out = io.BytesIO(); writer.write(out)
    with pytest.raises(AppError, match="No searchable text"):
        extract_pages("scan.pdf", out.getvalue())


def ruled_table_pdf():
    writer = PdfWriter(); page = writer.add_blank_page(320, 300)
    font = writer._add_object(DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")}))
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    commands = ["0.5 w"]
    for y in [200, 170, 140, 110]: commands.append(f"40 {y} m 280 {y} l S")
    for x in [40, 160, 280]: commands.append(f"{x} 200 m {x} 110 l S")
    for y, cells in [(180, ["Produkt", "Menge"]), (150, ["Alpha", "3"]), (120, ["Beta", "7"])]:
        for x, text in zip([50, 170], cells): commands.append(f"BT /F1 12 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET")
    stream = DecodedStreamObject(); stream.set_data("\n".join(commands).encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    out = io.BytesIO(); writer.write(out); return out.getvalue()


def test_simple_pdf_table_preserves_cell_relationships():
    pages, count, warnings = extract_pages("table.pdf", ruled_table_pdf())
    table = next(p for p in pages if p.kind == "table")
    assert "| Produkt | Menge |" in table.text
    assert "| Alpha | 3 |" in table.text and "| Beta | 7 |" in table.text
    assert table.page == 1 and count == 1
    assert any("simple table" in w for w in warnings)


def test_import_reports_pdf_and_section_progress(config, monkeypatch):
    service = Service(config, ollama=FakeOllama(config))
    updates = []
    update_job = service._update_job

    def observe(job_id, **values):
        update_job(job_id, **values)
        if values.get("progress"):
            updates.append(values["progress"])

    monkeypatch.setattr(service, "_update_job", observe)
    with TestClient(create_app(config, service=service)) as client:
        upload = client.post("/api/documents", headers={"X-Local-RAG": "1"}, files={
            "files": ("table.pdf", ruled_table_pdf(), "application/pdf"),
        })
        upload.raise_for_status()
        job_id = upload.json()["job_id"]
        assert wait_for_import(service, job_id)["status"] == "done"
        job = next(item for item in client.get("/api/status").json()["jobs"] if item["id"] == job_id)

    assert updates == [
        {"stage": "reading", "done": 0, "total": 0},
        {"stage": "reading", "done": 0, "total": 1},
        {"stage": "reading", "done": 1, "total": 1},
        {"stage": "splitting", "done": 0, "total": 0},
        {"stage": "splitting", "done": 0, "total": 1},
        {"stage": "splitting", "done": 1, "total": 1},
    ]
    assert job["chunks_done"] == job["chunks_total"] == 1


def test_table_headers_repeat_in_separate_blocks():
    blocks = table_blocks([["Key", "Description"]] + [[str(i), "Long explanation " * 5] for i in range(20)], max_chars=300)
    assert len(blocks) > 1 and all(b.startswith("| Key | Description |") for b in blocks)


def test_only_finished_documents_are_searchable_and_persist(config):
    store = Storage(config)
    doc, _ = store.stage_document("notes.md", b"Private notes")
    store.upsert_passages(doc, "notes.md", 0, [Passage(1, "Private notes")], [[1., 0., 0.]])
    assert store.search([1., 0., 0.]) == []
    store.finish_document(doc, 1, 1, [])
    assert store.search([1., 0., 0.])[0]["text"] == "Private notes"
    store.close()
    store = Storage(config)
    assert len(store.documents()) == 1 and len(store.search([1., 0., 0.])) == 1
    assert store.delete_document(doc)
    assert store.search([1., 0., 0.]) == []
    store.close()


def test_failed_import_cleans_up_partial_vectors(config):
    fake = FakeOllama(config); fake.fail_embedding = True
    service = Service(config, ollama=fake)
    job = wait_for_import(service, service.enqueue_import([("notes.txt", b"Some document text")])["job_id"])
    assert job["status"] == "error"
    assert service.store.documents()[0]["status"] == "error"
    assert not service.store.search([1., 0., 0.])
    service.close()


def test_reindex_uses_the_stored_original_and_replaces_stale_passages(config):
    service = Service(config, ollama=FakeOllama(config))
    with TestClient(create_app(config, service=service)) as client:
        content = b"# Notes\n\nSome old document text."
        doc_id, _ = service.store.stage_document("notes.md", content)
        service.store.save_sections(doc_id, build_index(extract_pages("notes.md", content)[0], flat_embeddings)[0])
        service.store.upsert_passages(doc_id, "notes.md", 20, [Passage(1, "Stale passage")], [[1., 0., 0.]])
        with service.store.lock, service.store.sql:
            service.store.sql.execute("UPDATE documents SET status='reindex' WHERE id=?", (doc_id,))
        path = f"/api/documents/{doc_id}"
        assert not service.store.search([1., 0., 0.])
        assert client.get(path + "/original").content == content
        response = client.post(path + "/reindex", headers={"X-Local-RAG": "1"})
        response.raise_for_status()
        assert wait_for_import(service, response.json()["job_id"])["status"] == "done"
        assert service.store.documents()[0]["status"] == "ready"
        assert [hit["text"] for hit in service.store.search([1., 0., 0.])] == ["Some old document text."]
        assert client.get(path + "/original").content == content


def test_model_version_mismatch_is_rejected(config):
    store = Storage(config); store.require_embedding("first")
    with pytest.raises(AppError, match="embedding model has changed"):
        store.require_embedding("second")
    store.close()


def test_document_overview_uses_opening_and_later_excerpts(config):
    fake = FakeOllama(config, [
        Decision(action="answer", query="", answer="It covers textile printing [S1] and daily maintenance [S3]."),
        Decision(action="answer", query="", answer="The evidence describes textile printing [S1]."),
    ])
    service = Service(config, ollama=fake)
    with TestClient(create_app(config, service=service)) as client:
        content = b"# Opening\n\nTextile screen manufacturing.\n\n# Production\n\nPlating procedure.\n\n# Maintenance\n\nInspect the equipment daily."
        job_id = service.enqueue_import([("manual.md", content)])["job_id"]
        assert wait_for_import(service, job_id)["status"] == "done"
        headers = {"X-Local-RAG": "1"}
        chat = client.post("/api/chats", headers=headers).raise_for_status().json()
        path = f"/api/chats/{chat['id']}/messages"
        for question in ("whats the document about", "are you sure?"):
            response = client.post(path, headers=headers, json={"question": question}).raise_for_status()
            answer = json.loads(response.text.splitlines()[-1])
            assert answer["type"] == "answer" and not answer["warnings"]
            message = answer["message"]
            assert [source["heading"] for source in message["sources"]] == ["Opening", "Production", "Maintenance"]
            assert message["trace"] == [{"action": "read_document_overview", "count": 3}]
    assert len(fake.received) == 2
    for messages, final in fake.received:
        assert final
        assert "Textile screen manufacturing." in messages[-1]["content"]
        assert all(message["role"] != "assistant" for message in messages)


def test_llm_directs_search_and_followup_uses_history(config):
    fake = FakeOllama(config, [Decision(action="search_documents", query="Häufigkeit der Wiederherstellungstests", answer=""), Decision(action="answer", query="", answer="Einmal pro Quartal. [S1]")])
    service = Service(config, ollama=fake)
    wait_for_import(service, service.enqueue_import([("IT.md", "Einmal pro Quartal wird die Wiederherstellung geprüft.".encode())])["job_id"])
    chat = service.store.new_chat()
    service.store.add_message(chat["id"], "user", "Wie sichern wir Dateien?")
    service.store.add_message(chat["id"], "assistant", "Wir verwenden Backups.")
    history, cancel = service.prepare_chat(chat["id"], "Und wie oft testen wir sie?")
    try: events = list(service.chat_events(chat["id"], "Und wie oft testen wir sie?", history, cancel))
    finally: service.release_run(chat["id"])
    result = events[-1]
    assert result["type"] == "answer" and result["message"]["sources"][0]["name"] == "IT.md"
    assert any(m["content"] == "Wie sichern wir Dateien?" for m in fake.received[0][0])
    assert events[1]["query"] == "Häufigkeit der Wiederherstellungstests"
    assert service.store.chat(chat["id"])["messages"][-1]["content"].endswith("[S1]")
    service.close()


def test_search_loop_is_bounded(config):
    decision = Decision(action="search_documents", query="same query", answer="")
    fake = FakeOllama(config, [decision, decision, decision])
    service = Service(config, ollama=fake)
    job = service.enqueue_import([("notes.txt", b"Notes describe a scheduled inspection.")])["job_id"]
    assert wait_for_import(service, job)["status"] == "done"
    chat = service.store.new_chat(); history, cancel = service.prepare_chat(chat["id"], "Question")
    try: events = list(service.chat_events(chat["id"], "Question", history, cancel))
    finally: service.release_run(chat["id"])
    assert len(fake.received) == 3 and events[-1]["type"] == "error"
    assert len([e for e in events if e["type"] == "search"]) == 1
    service.close()


@pytest.mark.parametrize(("recommendation", "expected_thinking"), [(False, False), (True, True), (None, True)])
def test_unanswered_document_question_uses_knowledge_without_source_passages(
    config, recommendation, expected_thinking,
):
    chat_calls = []

    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": name, "digest": "embedding-test"}
                for name in (config.chat_model, config.embedding_model)
            ]})
        body = json.loads(request.content)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0, 0.0] for _ in body["input"]]})
        assert request.url.path == "/api/chat"
        chat_calls.append(body)
        if len(chat_calls) == 1:
            content = json.dumps({"action": "search_documents", "query": "nickel solution green cause", "answer": ""})
        elif len(chat_calls) == 2:
            route = {"action": "answer_from_knowledge", "query": "", "answer": ""}
            if recommendation is not None:
                route["use_thinking"] = recommendation
            content = json.dumps(route)
        else:
            content = "Nickel ions absorb parts of the visible spectrum. [S1]"
            if "format" in body:
                content = json.dumps({"answer": content})
        return httpx.Response(200, text=json.dumps({"message": {"content": content}, "done": True}) + "\n")

    model = LocalOllama(config)
    model.client.close()
    model.client = httpx.Client(base_url=model.BASE_URL, transport=httpx.MockTransport(handler), trust_env=False)
    with TestClient(create_app(config, service=Service(config, ollama=model))) as client:
        service = client.app.state.service
        job = service.enqueue_import([("manual.txt", b"The plating solution sometimes looks green.")])["job_id"]
        assert wait_for_import(service, job)["status"] == "done"
        chat = service.store.new_chat()
        service.store.add_message(chat["id"], "user", "Why is the nickel solution green?")
        service.store.add_message(chat["id"], "assistant", "A prior reply with no evidence.")
        response = client.post(f"/api/chats/{chat['id']}/messages", headers={"X-Local-RAG": "1"},
                               json={"question": "Why does it look green instead of blue?"}).raise_for_status()
        events = [json.loads(line) for line in response.text.splitlines()]
        reply = events[-1]["message"]
        assert any(event["type"] == "search" and event["count"] == 1 for event in events)
        assert any(event.get("stage") == "general_knowledge" for event in events[:-1])
        assert reply["content"] == "Nickel ions absorb parts of the visible spectrum."
        assert reply["sources"] == []
        assert [item["action"] for item in reply["trace"]] == ["search_documents", "answer_from_knowledge"]
        assert reply["trace"][-1]["use_thinking"] is expected_thinking
    # One search decision, one evidence review and one answer. The evidence
    # review provides the mode without a separate classification request.
    search, review, fallback = chat_calls
    assert search["format"]["properties"]["action"]["enum"] == ["search_documents"]
    assert "use_thinking" not in search["format"]["properties"]
    assert review["think"] is False
    _, fallback_schema = review["format"]["anyOf"]
    assert "use_thinking" in fallback_schema["required"]
    assert fallback_schema["properties"]["answer"] == {"const": ""}
    assert fallback["think"] is expected_thinking
    if expected_thinking:
        assert "format" not in fallback
    else:
        assert list(fallback["format"]["properties"]) == ["answer"]
    messages = fallback["messages"]
    assert "Why is the nickel solution green?" in [message["content"] for message in messages]
    assert all(message["role"] != "assistant" and "sometimes looks green" not in message["content"] for message in messages)


def test_scope_followup_retries_a_broad_assessment_search(config):
    class ComparingOllama(FakeOllama):
        def decide(self, messages, cancel, final=False, search_only=False):
            if not self.received:
                assert search_only
            elif len(self.received) == 1:
                assert search_only
                assert "specific candidates by name" in messages[-1]["content"]
            else:
                assert not search_only
            return super().decide(messages, cancel, final=final)

    fake = ComparingOllama(config, [
        Decision(action="search_documents", query="beste Thermosflasche im Winter", answer=""),
        Decision(action="search_documents", query="Atlas Boreal Isolierung Frosttest", answer=""),
        Decision(action="answer", query="", answer="Für Wärmeisolierung würde ich Atlas wählen [S1]."),
    ])
    service = Service(config, ollama=fake)
    try:
        job_id = service.enqueue_import([("Frosttest.md", b"Atlas stayed warm for eight hours. Boreal stayed warm for four hours.")])["job_id"]
        assert wait_for_import(service, job_id)["status"] == "done"
        chat = service.store.new_chat()
        question = "Ich meine im Winter."
        history = [{"role": "user", "content": "Was ist die beste Thermosflasche?", "error": False}]
        _, cancel = service.prepare_chat(chat["id"], question)
        try:
            events = list(service.chat_events(chat["id"], question, history, cancel))
        finally:
            service.release_run(chat["id"])
        assert [event["query"] for event in events if event["type"] == "search"] == [
            "beste Thermosflasche im Winter", "Atlas Boreal Isolierung Frosttest",
        ]
        assert events[-1]["type"] == "answer" and not events[-1]["warnings"]
    finally:
        service.close()


def test_model_can_expand_a_match_without_a_second_vector_search(config):
    class TopicOllama(FakeOllama):
        def embed(self, texts, query=False, keep_alive=0):
            return [[1., 0., 0.] if query or "Sicherung" in text else [0., 1., 0.] for text in texts]

    fake = TopicOllama(config, [
        Decision(action="search_documents", query="Sicherung", answer=""),
        Decision(action="expand_context", query="[S1]", answer=""),
        Decision(action="answer", query="", answer="Die zweite Anweisung ergänzt das Verfahren. [S1]"),
    ])
    service = Service(config, ollama=fake)
    first = "Sicherung Die Werte werden gemeinsam dokumentiert und regelmäßig geprüft. " * 47
    second = "Wiederherstellung Die zweite Anweisung wird vor jedem erstmaligen Einsatz überprüft. " * 43
    document = f"# Verfahren\n\n{first.strip()}\n\n{second.strip()}"
    job = wait_for_import(service, service.enqueue_import([("Verfahren.md", document.encode())])["job_id"])
    assert job["status"] == "done"
    chat = service.store.new_chat()
    history, cancel = service.prepare_chat(chat["id"], "Was folgt nach der Sicherung?")
    try:
        events = list(service.chat_events(chat["id"], "Was folgt nach der Sicherung?", history, cancel))
    finally:
        service.release_run(chat["id"])
    match = next(e for e in events if e["type"] == "search")["sources"][0]
    reply = events[-1]["message"]
    expanded = reply["sources"][0]
    assert events[-1]["type"] == "answer" and "Wiederherstellung" not in match["text"]
    assert expanded["label"] == match["label"] == "S1" and match["text"] in expanded["text"]
    assert "zweite Anweisung" in expanded["text"]
    assert [t["action"] for t in reply["trace"]] == ["search_documents", "expand_context"]
    service.close()


def test_invalid_source_labels_are_removed():
    answer, warnings = checked_citations("Backups. [S1] Another claim. [S99]", [{"label": "S1"}])
    assert "[S1]" in answer and "S99" not in answer and warnings


def test_local_api_rejects_cross_origin_changes_and_preserves_chat(config):
    service = Service(config, ollama=FakeOllama(config))
    with TestClient(create_app(config, service=service)) as client:
        assert client.get("/").status_code == 200
        assert "connect-src 'self'" in client.get("/").headers["content-security-policy"]
        assert client.post("/api/chats").status_code == 403
        assert client.post("/api/chats", headers={"X-Local-RAG": "1", "Origin": "https://other.example"}).status_code == 403
        headers = {"X-Local-RAG": "1"}
        chat = client.post("/api/chats", headers=headers).json()
        response = client.post(f"/api/chats/{chat['id']}/messages", json={"question": "Hallo"}, headers=headers)
        events = [json.loads(line) for line in response.text.splitlines()]
        assert events[-1]["type"] == "answer"
        assert len(client.get(f"/api/chats/{chat['id']}").json()["messages"]) == 2
        assert not service.operation_lock.locked()


def test_local_ollama_uses_query_instruction_and_no_proxy(config, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "https://external.example")
    monkeypatch.setenv("HTTPS_PROXY", "http://external.example:8080")
    ollama = LocalOllama(config)
    received = []
    def handler(request):
        assert str(request.url) == "http://127.0.0.1:11434/api/embed"
        received.append(json.loads(request.content))
        return httpx.Response(200, json={"embeddings": [[1., 0., 0.]]})
    ollama.client.close()
    ollama.client = httpx.Client(base_url=ollama.BASE_URL, transport=httpx.MockTransport(handler), trust_env=False)
    ollama.embed(["German document"])
    ollama.embed(["Welche Regeln gelten?"], query=True)
    assert received[0]["input"] == ["German document"]
    assert received[1]["input"][0].startswith("Instruct: ") and "Query: Welche Regeln gelten?" in received[1]["input"][0]
    assert received[1]["keep_alive"] == 0
    ollama.close()


def test_local_summary_reads_only_the_final_answer(config):
    def handler(request):
        body = json.loads(request.content)
        assert body["think"] is True and "format" not in body
        parts = [
            {"message": {"thinking": "Draft reasoning.", "content": ""}, "done": False},
            {"message": {"content": "The manual covers plating [S1]."}, "done": True,
             "prompt_eval_count": 40, "eval_count": 10},
        ]
        return httpx.Response(200, text="\n".join(map(json.dumps, parts)))

    model = LocalOllama(config)
    model.client.close()
    model.client = httpx.Client(base_url=model.BASE_URL, transport=httpx.MockTransport(handler), trust_env=False)
    try:
        reply = model.answer_text([{"role": "user", "content": "Summarize the document"}], threading.Event())
        assert reply.answer == "The manual covers plating [S1]."
        assert reply.context_tokens == 50
    finally:
        model.close()


def test_context_usage_reaches_chat_stream_and_saved_answer(config):
    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": name} for name in (config.chat_model, config.embedding_model)]})
        assert request.url.path == "/api/chat"
        decision = {"action": "answer", "query": "", "answer": "Hallo!"}
        parts = [
            {"message": {"content": json.dumps(decision)}},
            {"done": True, "prompt_eval_count": 1100, "eval_count": 100},
        ]
        return httpx.Response(200, text="\n".join(json.dumps(part) for part in parts))

    ollama = LocalOllama(config)
    ollama.client.close()
    ollama.client = httpx.Client(base_url=ollama.BASE_URL, transport=httpx.MockTransport(handler), trust_env=False)
    service = Service(config, ollama=ollama)
    with TestClient(create_app(config, service=service)) as client:
        headers = {"X-Local-RAG": "1"}
        chat = client.post("/api/chats", headers=headers).json()
        response = client.post(f"/api/chats/{chat['id']}/messages", json={"question": "Hallo"}, headers=headers)
        events = [json.loads(line) for line in response.text.splitlines()]
        counts = {"used_tokens": 1200, "limit_tokens": config.context_length}
        assert {"type": "context_usage", **counts} in events
        saved = client.get(f"/api/chats/{chat['id']}").json()["messages"][-1]
        assert {"action": "context_usage", **counts} in saved["trace"]


def test_malformed_model_output_has_only_one_repair(config):
    ollama = LocalOllama(config); count = 0
    def handler(request):
        nonlocal count; count += 1
        return httpx.Response(200, text=json.dumps({"message": {"content": '{"action":"run_shell","query":"rm","answer":""}'}}) + "\n")
    ollama.client.close()
    ollama.client = httpx.Client(base_url=ollama.BASE_URL, transport=httpx.MockTransport(handler), trust_env=False)
    with pytest.raises(AppError, match="invalid action twice"):
        ollama.decide([{"role": "user", "content": "Write a poem"}], threading.Event())
    assert count == 2
    ollama.close()

