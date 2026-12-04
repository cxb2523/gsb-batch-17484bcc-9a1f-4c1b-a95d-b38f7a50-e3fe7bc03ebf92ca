"""API-level tests for the /search endpoint's cancellation and assembly behavior.

All LLM work goes through the real :class:`RAGPipeline` paired with a FakeLLM;
no Vertex credentials are involved. Search results are served by a stub search
service. Cancellation is exercised deterministically — either through a
controlled request stub for the disconnect watcher, or an LLM invoke hook /
ASGI disconnect message for the full endpoint path — so the suite never depends
on wall-clock scheduling.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseLLM
from langchain_core.outputs import Generation, LLMResult
from pydantic import PrivateAttr

from backend.app.api import search_endpoints as se
from backend.app.api.search_endpoints import router
from backend.app.core.rag_pipeline import INTERRUPTED_PLACEHOLDER_WARNING, RAGPipeline
from backend.app.dependencies import get_rag_pipeline_dep, get_search_service_dep


class FakeLLM(BaseLLM):
    """Fake model whose responses are queued per call; supports an invoke hook."""

    _responses: List[str] = PrivateAttr(default_factory=list)
    _on_invoke = PrivateAttr(default=None)
    call_count: int = 0

    def __init__(self, responses: List[str], on_invoke=None):
        super().__init__()
        self._responses = list(responses)
        self._on_invoke = on_invoke
        self.call_count = 0

    def _consume(self, prompts):
        generations = []
        for _ in prompts:
            if self._on_invoke is not None:
                self._on_invoke(self.call_count)
            self.call_count += 1
            if not self._responses:
                raise RuntimeError("FakeLLM ran out of responses")
            generations.append([Generation(text=self._responses.pop(0))])
        return LLMResult(generations=generations)

    def _generate(self, prompts, stop=None, **kwargs):  # type: ignore[override]
        return self._consume(prompts)

    async def _agenerate(self, prompts, stop=None, **kwargs):  # type: ignore[override]
        # A real network call yields to the event loop; emulate that so tasks
        # started by the endpoint get scheduled between model invocations.
        await asyncio.sleep(0)
        return self._consume(prompts)

    @property
    def _llm_type(self) -> str:
        return "fake-api"


class StubRequest:
    """Minimal stand-in for Starlette's Request exposing only the watcher API."""

    def __init__(self, disconnect_after_polls: int = 0):
        self._disconnect_after_polls = disconnect_after_polls
        self._polls = 0

    async def is_disconnected(self) -> bool:
        self._polls += 1
        return self._polls > self._disconnect_after_polls


class AlwaysConnectedRequest:
    async def is_disconnected(self) -> bool:
        return False


class StubSearchService:
    def __init__(self, products: List[Dict[str, Any]]):
        self._products = products

    async def search_products(self, query: str, top_k: int = 5):
        return list(self._products)


def make_product(asin: str, description: str = "Material: Aluminum alloy. Weight: 1.2 lb."):
    return {
        "asin": asin,
        "product_title": f"Widget {asin}",
        "cleaned_item_description": description,
        "product_categories": "Testing",
        "reviews": [{"content": "Good.", "rating": 5, "verified_purchase": True}],
    }


def make_batch_response(*asins: str) -> str:
    return json.dumps(
        {
            "results": [
                {
                    "asin": asin,
                    "main_selling_points": [
                        {"title": "Reliability", "description": f"{asin} is reliable."}
                    ],
                    "best_for": f"buyers of {asin}",
                    "review_highlights": {
                        "overall_sentiment": "positive",
                        "positive": [
                            {"summary": "praise", "explanation": "well made", "quote": "Good."}
                        ],
                        "negative": [],
                    },
                    "key_specs": [{"feature": "Material", "detail": "Aluminum alloy"}],
                }
                for asin in asins
            ]
        }
    )


def build_app(products, llm):
    app = FastAPI()
    app.include_router(router)
    pipeline = RAGPipeline(llm)
    app.dependency_overrides[get_rag_pipeline_dep] = lambda: pipeline
    app.dependency_overrides[get_search_service_dep] = lambda: StubSearchService(products)
    return app, pipeline


def build_client(products, llm):
    app, pipeline = build_app(products, llm)
    return TestClient(app), pipeline


def run_asgi(app, receive, scope_query: bytes):
    """Drive an ASGI app in a fresh loop and return the captured response dict."""

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/search",
        "query_string": scope_query,
        "headers": [(b"host", b"testserver"), (b"accept", b"application/json")],
    }
    sent: Dict[str, Any] = {}

    async def capture_send(message):
        if message["type"] == "http.response.start":
            sent["status"] = message["status"]
        elif message["type"] == "http.response.body":
            sent.setdefault("body", b"")
            sent["body"] += message.get("body", b"")

    async def runner():
        await app(scope, receive, capture_send)

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(runner())
    finally:
        # Drain any remaining scheduled callbacks before closing so the loop
        # does not leak across tests.
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            loop.close()
    sent["payload"] = json.loads(sent["body"].decode())
    return sent


# ---------------------------------------------------------------------------
# Disconnect watcher unit tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_disconnect_watcher_sets_event_on_disconnect():
    """The watcher translates a client disconnect into the cancellation event."""
    event = asyncio.Event()
    request = StubRequest(disconnect_after_polls=2)

    watcher = asyncio.create_task(se._watch_client_disconnect(request, event))
    await asyncio.wait_for(watcher, timeout=2.0)

    assert event.is_set()


@pytest.mark.asyncio
async def test_disconnect_watcher_cancels_cleanly_without_disconnect():
    """When the pipeline finishes first, cancelling the watcher must not raise."""
    event = asyncio.Event()
    watcher = asyncio.create_task(
        se._watch_client_disconnect(AlwaysConnectedRequest(), event)
    )
    await asyncio.sleep(0)
    watcher.cancel()
    # The watcher re-raises CancelledError by design (it must not swallow the
    # loop's own cancellation); awaiting it surfaces that expected exception.
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(watcher, timeout=2.0)

    assert not event.is_set()


# ---------------------------------------------------------------------------
# Endpoint integration tests
# ---------------------------------------------------------------------------


def test_search_returns_full_results_when_not_interrupted():
    products = [make_product("A1"), make_product("A2")]
    llm = FakeLLM([make_batch_response("A1", "A2")])
    client, _ = build_client(products, llm)

    response = client.get("/search", params={"query": "widget", "products_k": 2})

    assert response.status_code == 200
    payload = response.json()
    assert payload["interrupted"] is False
    assert payload["warnings"] == []
    assert [item["asin"] for item in payload["results"]] == ["A1", "A2"]
    assert payload["results"][0]["analysis"]["best_for"] == "buyers of A1"


def test_search_cancellation_returns_partial_results_not_500(monkeypatch):
    """Cancellation driven through the real pipeline inside the endpoint.

    An ``http.disconnect`` arriving while the first model call is in flight is
    the same production path the disconnect watcher monitors. With one product
    per chunk, the remaining chunks must be gated by the cooperative
    cancellation check and returned as placeholders — never as a 500.
    """
    monkeypatch.setattr(se, "_DISCONNECT_POLL_SECONDS", 0)

    products = [make_product(f"A{i}") for i in range(1, 7)]
    state: Dict[str, list] = {"feed": []}

    def on_invoke(call_index: int) -> None:
        # The first model call is in flight when the disconnect is delivered.
        if call_index == 0:
            state["feed"].append({"type": "http.disconnect"})

    llm = FakeLLM(
        [
            make_batch_response("A1", "A2"),
            make_batch_response("A3", "A4"),
            make_batch_response("A5", "A6"),
        ],
        on_invoke=on_invoke,
    )
    app, pipeline = build_app(products, llm)
    pipeline.default_chunk_size = 2

    receive_calls = {"n": 0}

    async def receive():
        receive_calls["n"] += 1
        if receive_calls["n"] == 1:
            return {"type": "http.request", "body": b"", "more_body": False}
        if state["feed"]:
            return state["feed"].pop(0)
        await asyncio.sleep(0)
        return {"type": "http.request", "body": b"", "more_body": False}

    sent = run_asgi(app, receive, b"query=widget&products_k=6")
    payload = sent["payload"]

    assert sent["status"] == 200
    assert payload["interrupted"] is True
    assert payload["warnings"], "interruption reason must be surfaced in warnings"
    assert [item["asin"] for item in payload["results"]] == [f"A{i}" for i in range(1, 7)]

    # First chunk's real analyses preserved...
    assert payload["results"][0]["analysis"]["best_for"] == "buyers of A1"
    assert payload["results"][1]["analysis"]["best_for"] == "buyers of A2"
    # ...remaining products carry interruption placeholders.
    for item in payload["results"][2:]:
        analysis = item["analysis"]
        assert analysis["best_for"] == "Information unavailable"
        assert INTERRUPTED_PLACEHOLDER_WARNING in analysis["warnings"]

    # Only the in-flight call happened; no new calls after the signal.
    assert llm.call_count == 1


def test_search_real_disconnect_message_drives_cancellation(monkeypatch):
    """An actual http.disconnect on the receive channel yields the partial 200."""
    # Zero poll interval makes the watcher's scheduling deterministic: it
    # yields control but never blocks on a timer between disconnect checks.
    monkeypatch.setattr(se, "_DISCONNECT_POLL_SECONDS", 0)

    products = [make_product("A1"), make_product("A2"), make_product("A3")]
    state: Dict[str, list] = {"feed": []}

    def on_invoke(call_index: int) -> None:
        # The first model call is in flight when the disconnect is delivered.
        if call_index == 0:
            state["feed"].append({"type": "http.disconnect"})

    llm = FakeLLM(
        [make_batch_response("A1"), make_batch_response("A2"), make_batch_response("A3")],
        on_invoke=on_invoke,
    )
    app, pipeline = build_app(products, llm)
    # One product per chunk so a disconnect during the first call leaves
    # subsequent chunks waiting behind the cancellation check.
    pipeline.default_chunk_size = 1

    receive_calls = {"n": 0}

    async def receive():
        receive_calls["n"] += 1
        if receive_calls["n"] == 1:
            return {"type": "http.request", "body": b"", "more_body": False}
        if state["feed"]:
            return state["feed"].pop(0)
        await asyncio.sleep(0)
        return {"type": "http.request", "body": b"", "more_body": False}

    sent = run_asgi(app, receive, b"query=widget&products_k=3")
    payload = sent["payload"]

    assert sent["status"] == 200
    assert payload["interrupted"] is True
    assert payload["warnings"]
    assert llm.call_count == 1
    assert payload["results"][0]["analysis"]["best_for"] == "buyers of A1"
    assert INTERRUPTED_PLACEHOLDER_WARNING in payload["results"][1]["analysis"]["warnings"]
    assert INTERRUPTED_PLACEHOLDER_WARNING in payload["results"][2]["analysis"]["warnings"]


def test_search_non_cancellation_exception_returns_500():
    """Non-cancellation errors must not be swallowed into placeholder responses."""
    products = [make_product("A1")]

    class ExplodingLLM(FakeLLM):
        async def _agenerate(self, prompts, stop=None, **kwargs):  # type: ignore[override]
            raise RuntimeError("vertex backend down")

    client, _ = build_client(products, ExplodingLLM([]))
    response = client.get("/search", params={"query": "widget"})

    assert response.status_code == 500
    assert "vertex backend down" in response.json()["detail"]


def test_search_response_order_matches_input_with_placeholders():
    """Missing analyses are filled with placeholders while order stays strict."""
    products = [make_product("A1"), make_product("A2"), make_product("A3")]
    # Model only answers for the middle product.
    llm = FakeLLM([make_batch_response("A2")])
    client, _ = build_client(products, llm)

    response = client.get("/search", params={"query": "widget", "products_k": 3})

    assert response.status_code == 200
    payload = response.json()
    assert [item["asin"] for item in payload["results"]] == ["A1", "A2", "A3"]
    assert payload["results"][0]["analysis"]["best_for"] == "Information unavailable"
    assert payload["results"][1]["analysis"]["best_for"] == "buyers of A2"
    assert payload["results"][2]["analysis"]["best_for"] == "Information unavailable"
