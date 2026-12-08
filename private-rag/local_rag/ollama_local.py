"""All application network traffic is confined to this fixed loopback endpoint.

No cloud model, remote base URL, proxy, web fetch, download, or fallback is used.
Model downloads are an explicit, separate installation step.
"""

import json
import math
import threading
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from .config import AppError, Config, RunCancelled


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["search_documents", "expand_context", "answer", "answer_from_knowledge"]
    query: str = Field(max_length=400)
    answer: str = Field(max_length=12000)
    # Only the general-knowledge fallback consumes this flag. A missing choice
    # keeps thinking enabled, and strict validation rejects strings such as "false".
    use_thinking: bool = Field(default=True, strict=True)
    _context_tokens: int | None = PrivateAttr(default=None)

    @property
    def context_tokens(self) -> int | None:
        return self._context_tokens


class DirectReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str = Field(max_length=12000)


class LocalOllama:
    BASE_URL = "http://127.0.0.1:11434"

    def __init__(self, config: Config):
        self.config = config
        # Deliberately ignore proxy and OLLAMA_HOST environment variables.
        self.client = httpx.Client(
            base_url=self.BASE_URL,
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(240.0, connect=4.0),
        )

    def close(self):
        self.client.close()

    def installed_models(self) -> dict:
        try:
            response = self.client.get("/api/tags", timeout=4)
            response.raise_for_status()
            return {m["name"]: m for m in response.json().get("models", [])}
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise AppError("Ollama is not reachable. Open the Ollama app, then try again.") from exc

    def require_models(self):
        installed = self.installed_models()
        missing = [m for m in (self.config.chat_model, self.config.embedding_model) if m not in installed]
        if missing:
            raise AppError("Download the missing local model first: " + ", ".join(missing))

    def embedding_digest(self):
        model = self.installed_models().get(self.config.embedding_model)
        if not model:
            raise AppError(f"The local embedding model is missing. Download {self.config.embedding_model} first.")
        return model["digest"]

    def embed(self, texts: list[str], *, query=False, keep_alive=0) -> list[list[float]]:
        if not texts:
            return []
        inputs = texts
        if query:
            inputs = [
                "Instruct: Retrieve relevant document passages that answer the question.\nQuery: " + t
                for t in texts
            ]
        try:
            response = self.client.post("/api/embed", json={
                "model": self.config.embedding_model,
                "input": inputs,
                "truncate": False,
                "dimensions": self.config.dimensions,
                "keep_alive": keep_alive,
                "options": {
                    "num_ctx": self.config.embedding_context_length,
                    "num_batch": 32,
                    "num_gpu": 0,
                    "use_mmap": True,
                },
            })
            response.raise_for_status()
            vectors = response.json()["embeddings"]
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise AppError("Local embedding failed. Check that the embedding model is installed and Ollama has enough memory.") from exc
        if len(vectors) != len(texts) or any(
            len(v) != self.config.dimensions or not all(math.isfinite(x) for x in v)
            or sum(x * x for x in v) == 0 for v in vectors
        ):
            raise AppError("Ollama returned invalid embedding vectors. The index was not updated.")
        return vectors

    def release_embedding(self):
        try:
            self.client.post("/api/embed", json={"model": self.config.embedding_model, "input": [], "keep_alive": 0}, timeout=4)
        except httpx.HTTPError:
            pass  # The short indexing lease also expires automatically.

    def _chat_completion(self, messages, cancel, *, schema=None, think=False, max_output=850):
        if cancel.is_set():
            raise RunCancelled("Response stopped.")
        request = {
            "model": self.config.chat_model,
            "messages": messages,
            "think": think,
            "stream": True,
            "keep_alive": 0,
            "options": {
                "num_ctx": self.config.context_length,
                "num_predict": max_output,
                "temperature": 0,
                "num_batch": 128,
            },
        }
        if schema is not None:
            request["format"] = schema
        content = ""
        context_tokens = None
        try:
            with self.client.stream("POST", "/api/chat", json=request) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if cancel.is_set():
                        raise RunCancelled("Response stopped.")
                    if not line:
                        continue
                    part = json.loads(line)
                    if part.get("error"):
                        raise AppError("The local model could not complete the response. Try a shorter question or close other memory-heavy apps.")
                    content += part.get("message", {}).get("content", "")
                    if part.get("done"):
                        prompt_tokens, output_tokens = part.get("prompt_eval_count"), part.get("eval_count")
                        if type(prompt_tokens) is int and type(output_tokens) is int and min(prompt_tokens, output_tokens) >= 0:
                            context_tokens = prompt_tokens + output_tokens
                    if len(content) > 20000:
                        raise AppError("The local model exceeded the response limit. Please ask a shorter question.")
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise AppError("The connection to local Ollama failed. Check Ollama and try again.") from exc
        return content, context_tokens

    def answer_text(self, messages, cancel, *, think=True):
        # Some Qwen3 templates open a thinking block even with think=false.
        # Constrain the direct reply to an answer field so generation starts
        # with the requested output. In thinking mode, Ollama separates the draft.
        schema = None if think else DirectReply.model_json_schema()
        content, context_tokens = self._chat_completion(
            messages, cancel, schema=schema, think=think, max_output=1700,
        )
        if not think:
            try:
                content = DirectReply.model_validate_json(content).answer
            except ValidationError as exc:
                raise AppError("The local model did not return a usable direct answer.") from exc
        if not content.strip() or len(content) > 12000:
            raise AppError("The local model did not return a usable answer.")
        decision = Decision(action="answer", query="", answer=content.strip())
        decision._context_tokens = context_tokens
        return decision

    def decide(self, messages: list[dict], cancel: threading.Event, *, final=False, search_only=False) -> Decision:
        schema = Decision.model_json_schema()
        allowed = ("search_documents",) if search_only else ("answer", "answer_from_knowledge") if final else ()
        properties = schema["properties"]
        actions = allowed or properties["action"]["enum"]
        properties["action"]["enum"] = [action for action in actions if action != "answer_from_knowledge"]
        thinking_field = properties.pop("use_thinking")
        if not search_only:
            # Separate the fallback shape so Ollama's grammar can enforce empty
            # query and answer fields. This call plans the reply; the next call writes it.
            # Strip the Python default from the schema so Qwen chooses the mode itself.
            fallback_fields = {
                "action": {"const": "answer_from_knowledge"},
                "query": {"const": ""},
                "answer": {"const": ""},
                "use_thinking": {"type": thinking_field["type"]},
            }
            schema = {"anyOf": [schema, {
                "type": "object",
                "properties": fallback_fields,
                "required": list(fallback_fields),
                "additionalProperties": False,
            }]}
        request_messages = list(messages)
        # One repair only. A malformed response cannot create an infinite tool loop.
        for attempt in range(2):
            content, context_tokens = self._chat_completion(request_messages, cancel, schema=schema)
            try:
                decision = Decision.model_validate_json(content)
                if allowed and decision.action not in allowed:
                    raise ValueError("The action is unavailable")
                if decision.action in {"search_documents", "expand_context"} and not decision.query.strip():
                    raise ValueError("Expected a search query or source label")
                if decision.action == "answer" and not decision.answer.strip():
                    raise ValueError("Expected a non-empty answer")
                if decision.action == "answer_from_knowledge" and (decision.query.strip() or decision.answer.strip()):
                    raise ValueError("Expected an empty query and answer for the fallback")
                decision._context_tokens = context_tokens
                return decision
            except (ValidationError, ValueError):
                if search_only:
                    repair_hint = "Use search_documents with a search phrase and an empty answer."
                elif final:
                    repair_hint = "Use answer with a cited reply, or answer_from_knowledge with an empty query and answer."
                else:
                    repair_hint = "Use only one of the currently available actions."
                if not search_only:
                    repair_hint += " For answer_from_knowledge, return empty query and answer fields and a boolean use_thinking."
                request_messages = messages + [{
                    "role": "user",
                    "content": "Your previous response did not match the schema. Return exactly one valid JSON object. "
                    + repair_hint,
                }]
        raise AppError("The local model returned an invalid action twice. The request was stopped; no command was executed. Please rephrase your question.")

