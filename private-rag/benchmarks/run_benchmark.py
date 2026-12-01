"""Run the current Local Library pipeline on synthetic documents using loopback Ollama."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time

import httpx

ROOT = Path(__file__).resolve().parent
APP_ROOT = ROOT.parent
sys.path.insert(0, str(APP_ROOT))

from local_rag.config import Config
from local_rag.ollama_local import LocalOllama
from local_rag.service import Service


CHAT_MODELS = ("qwen3:1.7b", "qwen3:4b")
EMBEDDING_MODELS = ("qwen3-embedding:0.6b", "qwen3-embedding:4b")
SETTINGS = {"dimensions": 1024, "context_length": 4096, "embedding_batch_size": 1, "embedding_context_length": 512}
SAMPLE_SECONDS = 0.20


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def local_client():
    return httpx.Client(base_url=LocalOllama.BASE_URL, trust_env=False, follow_redirects=False)


def json_get(client, endpoint, timeout=4):
    response = client.get(endpoint, timeout=timeout)
    response.raise_for_status()
    return response.json()


def append(path, row):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"at": timestamp(), **row}, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def read_rows(path):
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)


def system_memory():
    result = {}
    for key, command in {
        "memory_pressure": ("/usr/bin/memory_pressure", "-Q"),
        "swap_usage": ("/usr/sbin/sysctl", "-n", "vm.swapusage"),
    }.items():
        try:
            result[key] = subprocess.check_output(command, text=True, timeout=3).strip()
        except (OSError, subprocess.SubprocessError) as error:
            result[key] = {"error": str(error)}
    return result


class PeakSampler:
    def __init__(self, names):
        self.names = set(names)
        self.stop = threading.Event()
        self.client = local_client()
        self.peaks = {"total_bytes": None, "total_vram_bytes": None, "all_loaded_bytes": None, "per_model": {}, "samples": 0, "errors": 0}
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def sample(self):
        try:
            models = json_get(self.client, "/api/ps", timeout=0.8).get("models", [])
            selected = [model for model in models if model.get("name", model.get("model")) in self.names]
            self.peaks["samples"] += 1
            for key, value in {
                "total_bytes": sum(model.get("size", 0) for model in selected),
                "total_vram_bytes": sum(model.get("size_vram", 0) for model in selected),
                "all_loaded_bytes": sum(model.get("size", 0) for model in models),
            }.items():
                self.peaks[key] = max(self.peaks[key] or 0, value)
            for model in selected:
                name = model.get("name", model.get("model"))
                peak = self.peaks["per_model"].setdefault(name, {"size_bytes": 0, "size_vram_bytes": 0})
                peak["size_bytes"] = max(peak["size_bytes"], model.get("size", 0))
                peak["size_vram_bytes"] = max(peak["size_vram_bytes"], model.get("size_vram", 0))
        except (httpx.HTTPError, ValueError, TypeError) as error:
            self.peaks["errors"] += 1
            self.peaks["last_error"] = str(error)

    def poll(self):
        while not self.stop.wait(SAMPLE_SECONDS):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self.peaks

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()
        self.client.close()


class RecordedOllama(LocalOllama):
    def __init__(self, config):
        super().__init__(config)
        self.decisions = []

    def decide(self, messages, cancel, **kwargs):
        start = time.monotonic()
        try:
            decision = super().decide(messages, cancel, **kwargs)
        except Exception as error:
            self.decisions.append({"elapsed_s": time.monotonic() - start, "error": str(error)})
            raise
        self.decisions.append({"elapsed_s": time.monotonic() - start, **decision.model_dump()})
        return decision


@contextmanager
def opened_service(data_dir, chat_model, embedding_model):
    config = Config(data_dir, chat_model=chat_model, embedding_model=embedding_model, **SETTINGS)
    ollama = RecordedOllama(config)
    try:
        service = Service(config, ollama=ollama)
    except BaseException:
        ollama.close()
        raise
    try:
        yield service
    finally:
        service.close()


def source_citations(answer, sources):
    by_label = {source["label"]: source for source in sources}
    labels = dict.fromkeys(re.findall(r"\[(S[0-9]+)\]", answer))
    return [{"label": label, "name": by_label[label]["name"], "location": by_label[label]["location"]}
            for label in labels if label in by_label]


def run_case(service, case, run_key):
    service.ollama.decisions.clear()
    memory_before = system_memory()
    event_log = []
    message = {}
    error = None
    with PeakSampler((service.config.chat_model, service.config.embedding_model)) as peaks:
        start = time.monotonic()
        try:
            chat = service.store.new_chat()
            chat_id = chat["id"]
            history, cancel = service.prepare_chat(chat_id, case["question"])
            try:
                for event in service.chat_events(chat_id, case["question"], history, cancel):
                    event_log.append(event)
                    if event["type"] in {"answer", "error"}:
                        message = event["message"]
                        if event["type"] == "error":
                            error = message["content"]
            finally:
                service.release_run(chat_id)
            if not message:
                error = "The app returned no final answer or error event."
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - start
    sources = message.get("sources", [])
    answer = message.get("content", "") if not error else ""
    return {
        "run_key": run_key, "case_id": case["id"], "question": case["question"], "reference": case["reference"],
        "targets": case["targets"], "chat_model": service.config.chat_model, "embedding_model": service.config.embedding_model,
        "status": "error" if error else "ok", "error": error, "elapsed_s": elapsed, "answer": answer,
        "sources": sources, "citations": source_citations(answer, sources), "trace": message.get("trace", []),
        "decisions": service.ollama.decisions.copy(), "events": event_log, "ollama_peak": peaks,
        "system_memory_before": memory_before, "system_memory_after": system_memory(),
    }


def build_index(results_dir, files, chat_model, embed_model, index_key):
    index_log = results_dir / "indexes.jsonl"
    for record in reversed(list(read_rows(index_log))):
        path = results_dir / record["index_directory"]
        if record["index_key"] == index_key and record["status"] == "done" and (path / "library.sqlite3").is_file():
            with opened_service(path, chat_model, embed_model) as service:
                current = sorted((document["name"], document["status"]) for document in service.store.documents())
            if current == sorted((name, "ready") for name, _ in files):
                print(f"Reusing isolated index for {embed_model}", flush=True)
                return path
    path = Path(tempfile.mkdtemp(prefix="index-", dir=results_dir))
    print(f"Indexing {len(files)} documents with {embed_model}", flush=True)
    memory_before = system_memory()
    with opened_service(path, chat_model, embed_model) as service:
        with PeakSampler((embed_model,)) as peaks:
            start = time.monotonic()
            job = service.enqueue_import(files)["job_id"]
            while True:
                with service.jobs_lock:
                    progress = dict(service.jobs[job])
                if progress["status"] in {"done", "error"}:
                    break
                time.sleep(0.10)
            elapsed = time.monotonic() - start
        documents = service.store.documents()
    record = {
        "index_key": index_key, "index_directory": path.name, "embedding_model": embed_model, "elapsed_s": elapsed,
        "status": progress["status"], "errors": progress["errors"], "warnings": progress["warnings"],
        "documents": documents, "chunks": sum(document["chunks"] for document in documents), "ollama_peak": peaks,
        "system_memory_before": memory_before, "system_memory_after": system_memory(),
    }
    append(index_log, record)
    print(f"Index {record['status']} in {elapsed:.2f}s with {record['chunks']} chunks", flush=True)
    if record["status"] != "done":
        print(json.dumps(record["errors"], ensure_ascii=False), file=sys.stderr, flush=True)
        return None
    return path


def load_study():
    files = [(path.name, path.read_bytes()) for path in sorted((ROOT / "corpus").glob("*.md"))]
    if not files:
        raise ValueError("corpus/ contains no .md files")
    cases = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
    valid_names = {name for name, _ in files}
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases.json must be a non-empty list")
    for case in cases:
        if not isinstance(case, dict) or not all(isinstance(case.get(key), str) and case[key].strip() for key in ("id", "question", "reference")):
            raise ValueError("Every case requires non-empty string id, question and reference fields")
        if not isinstance(case.get("targets"), list) or any(not isinstance(target, str) or target not in valid_names for target in case["targets"]):
            raise ValueError(f"Case {case['id']} targets must be names of included corpus files")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Case IDs must be unique")
    return files, cases


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def experiment(args, files, cases, results_dir):
    result_log = results_dir / "cases.jsonl"
    chat_models = args.chat_model or CHAT_MODELS
    embed_models = args.embedding_model or EMBEDDING_MODELS
    with local_client() as client:
        installed = {model["name"]: model for model in json_get(client, "/api/tags")["models"]}
        version = json_get(client, "/api/version")
    missing = (set(chat_models) | set(embed_models)) - installed.keys()
    if missing:
        raise ValueError("Missing local models: " + ", ".join(sorted(missing)))
    app_paths = [*sorted((APP_ROOT / "local_rag").glob("*.py")), APP_ROOT / "local_rag/assets/qwen3-tokenizer.json"]
    corpus_id = object_digest({"files": {name: hashlib.sha256(content).hexdigest() for name, content in files},
                               "app_code": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in app_paths},
                               "settings": SETTINGS, "ollama_version": version})
    models = {name: installed[name] for name in sorted(set(chat_models) | set(embed_models))}
    append(results_dir / "runs.jsonl", {"corpus_id": corpus_id, "settings": SETTINGS, "sample_interval_s": SAMPLE_SECONDS,
          "ollama": version, "model_metadata": models, "platform": platform.platform(), "python": platform.python_version(),
          "system_memory": system_memory()})
    completed = {row["run_key"] for row in read_rows(result_log) if row["status"] == "ok"}
    errors = 0
    for embed_model in embed_models:
        embed_id = models[embed_model]["digest"]
        index_key = object_digest([corpus_id, embed_model, embed_id])
        path = build_index(results_dir, files, chat_models[0], embed_model, index_key)
        if path is None:
            errors += len(cases) * len(chat_models)
            continue
        for chat_model in chat_models:
            with opened_service(path, chat_model, embed_model) as service:
                for case in cases:
                    run_key = object_digest([index_key, chat_model, models[chat_model]["digest"], case])
                    if run_key in completed:
                        print(f"Skip completed {chat_model} / {embed_model} / {case['id']}", flush=True)
                        continue
                    print(f"Running {chat_model} / {embed_model} / {case['id']}", flush=True)
                    row = run_case(service, case, run_key)
                    append(result_log, row)
                    errors += row["status"] == "error"
                    error = f" · {row['error']}" if row["error"] else ""
                    print(f"{row['status']} in {row['elapsed_s']:.2f}s{error}", flush=True)
    print(f"{errors} unsuccessful case(s) in this run. Results in {results_dir}", flush=True)
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Validate corpus and cases without starting inference")
    parser.add_argument("--chat-model", action="append", choices=CHAT_MODELS, help="Run only the selected chat model(s)")
    parser.add_argument("--embedding-model", action="append", choices=EMBEDDING_MODELS, help="Run only the selected embedding model(s)")
    args = parser.parse_args()
    try:
        files, cases = load_study()
        if args.validate:
            print(f"Validated {len(files)} corpus documents and {len(cases)} cases.")
            return 0
        results_dir = ROOT / "results"
        results_dir.mkdir(exist_ok=True)
        with (results_dir / "benchmark.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error("a benchmark already owns this results directory")
            return experiment(args, files, cases, results_dir)
    except (OSError, ValueError, httpx.HTTPError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
