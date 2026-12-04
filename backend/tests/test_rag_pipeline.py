import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest
from langchain_core.language_models import BaseLLM
from langchain_core.outputs import Generation, LLMResult
from pydantic import PrivateAttr

sys.path.append(str(Path(__file__).resolve().parents[2]))

from backend.app import config
from backend.app.core.rag_pipeline import (
    INTERRUPTED_PLACEHOLDER_WARNING,
    PLACEHOLDER_WARNING,
    RAGPipeline,
)


class FakeLLM(BaseLLM):
    """Deterministic LLM used to unit-test the batching logic.

    ``on_invoke`` (if provided) is called with the call index every time the
    model is invoked, which lets tests flip a cancellation event mid-flight.
    """

    _responses: List[str] = PrivateAttr(default_factory=list)
    _on_invoke: Optional[Callable[[int], None]] = PrivateAttr(default=None)
    call_count: int = 0
    prompts: List[str] = []

    def __init__(self, responses: List[str], on_invoke: Optional[Callable[[int], None]] = None):
        super().__init__()
        self._responses = list(responses)
        self._on_invoke = on_invoke
        self.call_count = 0
        self.prompts = []

    def _next_text(self) -> str:
        if not self._responses:
            raise RuntimeError("FakeLLM ran out of responses")
        return self._responses.pop(0)

    def _handle(self, prompts: List[str]) -> LLMResult:
        generations = []
        for prompt in prompts:
            self.prompts.append(prompt)
            if self._on_invoke is not None:
                self._on_invoke(self.call_count)
            self.call_count += 1
            generations.append([Generation(text=self._next_text())])
        return LLMResult(generations=generations)

    def _generate(self, prompts: List[str], stop=None, **kwargs) -> LLMResult:  # type: ignore[override]
        return self._handle(prompts)

    async def _agenerate(self, prompts: List[str], stop=None, **kwargs) -> LLMResult:  # type: ignore[override]
        # A real network call yields to the event loop; emulate that so
        # cooperative-cancellation state set by an invoke hook (or a concurrent
        # watcher) is observable between model invocations.
        import asyncio

        await asyncio.sleep(0)
        return self._handle(prompts)

    @property
    def _llm_type(self) -> str:
        return "fake"


def make_product(asin: str, description: str = "Material: Aluminum alloy. Weight: 1.2 lb.") -> Dict[str, Any]:
    return {
        "asin": asin,
        "product_title": f"Test Widget {asin}",
        "cleaned_item_description": description,
        "product_categories": "Testing,Widgets",
        "reviews": [
            {"content": "Great widget!", "rating": 5, "verified_purchase": True},
            {"content": "Works as expected.", "rating": 4, "verified_purchase": False},
        ],
    }


def make_analysis_payload(asin: str, best_for: Optional[str] = None) -> Dict[str, Any]:
    return {
        "asin": asin,
        "main_selling_points": [
            {"title": "Reliability", "description": f"{asin} performs consistently."}
        ],
        "best_for": best_for or f"QA engineers of {asin}",
        "review_highlights": {
            "overall_sentiment": "positive",
            "positive": [
                {
                    "summary": "Customers like the quality",
                    "explanation": "Reviewers praise the durable feel.",
                    "quote": "Great widget!",
                }
            ],
            "negative": [
                {
                    "summary": "Minor setup required",
                    "explanation": "Some users mention light assembly.",
                    "quote": "Works as expected.",
                }
            ],
        },
        "confidence": 0.9,
        "warnings": [],
        "key_specs": [
            {"feature": "Material", "detail": "Aluminum alloy"},
            {"feature": "Weight", "detail": "1.2 lb"},
        ],
    }


def make_batch_response(*asins: str) -> str:
    return json.dumps({"results": [make_analysis_payload(asin) for asin in asins]})


@pytest.fixture
def sample_products():
    return [make_product("ASIN-1")]


@pytest.fixture
def batch_response():
    return make_batch_response("ASIN-1")


@pytest.fixture
def batch_response_no_key_specs(batch_response):
    data = json.loads(batch_response)
    for result in data.get("results", []):
        result.pop("key_specs", None)
    return json.dumps(data)


@pytest.mark.asyncio
async def test_generate_batch_explanations_success(sample_products, batch_response, monkeypatch):
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    llm = FakeLLM([batch_response])
    pipeline = RAGPipeline(llm)

    result = await pipeline.generate_batch_explanations("wireless earbuds", sample_products)

    assert result.interrupted is False
    assert result.warnings == []
    analyses = result.analyses
    assert len(analyses) == 1
    analysis = analyses[0]
    assert analysis.asin == "ASIN-1"
    assert analysis.best_for == "QA engineers of ASIN-1"
    assert analysis.review_highlights.overall_sentiment == "positive"
    assert analysis.key_specs
    assert analysis.key_specs[0].feature == "Material"


@pytest.mark.asyncio
async def test_generate_batch_explanations_adds_fallback_key_specs(
    sample_products, batch_response_no_key_specs, monkeypatch
):
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    llm = FakeLLM([batch_response_no_key_specs])
    pipeline = RAGPipeline(llm)

    result = await pipeline.generate_batch_explanations("wireless earbuds", sample_products)

    assert len(result.analyses) == 1
    specs = result.analyses[0].key_specs
    assert specs
    features = {spec.feature for spec in specs}
    assert "Material" in features


@pytest.mark.asyncio
async def test_generate_batch_explanations_fallback_to_per_product(sample_products, batch_response, monkeypatch):
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    # First two responses cause the batch attempts to fail; subsequent responses are for per-product retries
    failing_responses = ["not json", "still not json", batch_response]
    llm = FakeLLM(failing_responses)
    pipeline = RAGPipeline(llm)

    result = await pipeline.generate_batch_explanations("wireless earbuds", sample_products, chunk_size=2)

    assert len(result.analyses) == 1
    assert result.analyses[0].asin == "ASIN-1"
    assert result.analyses[0].best_for == "QA engineers of ASIN-1"
    assert result.analyses[0].key_specs


@pytest.mark.asyncio
async def test_generate_batch_explanations_disabled(sample_products, batch_response, monkeypatch):
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", False)
    llm = FakeLLM([batch_response])
    pipeline = RAGPipeline(llm)

    result = await pipeline.generate_batch_explanations("wireless earbuds", sample_products)

    assert len(result.analyses) == 1
    assert result.analyses[0].asin == "ASIN-1"


# ---------------------------------------------------------------------------
# Multi-chunk merging, ordering and de-duplication
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multiple_chunks_merge_in_input_order(monkeypatch):
    """Normal multi-chunk run: every chunk is called and output order matches input."""
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    monkeypatch.setattr(config, "RAG_BATCH_SIZE", 2)
    products = [make_product(f"ASIN-{i}") for i in range(1, 6)]

    llm = FakeLLM(
        [
            make_batch_response("ASIN-1", "ASIN-2"),
            make_batch_response("ASIN-3", "ASIN-4"),
            make_batch_response("ASIN-5"),
        ]
    )
    pipeline = RAGPipeline(llm)

    # chunk_size is read by the pipeline at construction time; pass it explicitly.
    result = await pipeline.generate_batch_explanations("query", products, chunk_size=2)

    assert llm.call_count == 3
    assert result.interrupted is False
    assert [a.asin for a in result.analyses] == [f"ASIN-{i}" for i in range(1, 6)]
    assert all(a.best_for == f"QA engineers of ASIN-{i}" for i, a in enumerate(result.analyses, start=1))


@pytest.mark.asyncio
async def test_duplicate_asin_keeps_first_valid_analysis(monkeypatch):
    """Same asin in multiple chunks: the first valid analysis must win."""
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    monkeypatch.setattr(config, "RAG_BATCH_SIZE", 2)
    products = [make_product("DUP"), make_product("DUP"), make_product("ASIN-3")]

    first = make_analysis_payload("DUP", best_for="FIRST ANALYSIS WINS")
    second = make_analysis_payload("DUP", best_for="SECOND ANALYSIS LOSES")
    llm = FakeLLM(
        [
            json.dumps({"results": [first]}),
            json.dumps({"results": [second]}),
            make_batch_response("ASIN-3"),
        ]
    )
    pipeline = RAGPipeline(llm)

    result = await pipeline.generate_batch_explanations("query", products, chunk_size=2)

    assert [a.asin for a in result.analyses] == ["DUP", "DUP", "ASIN-3"]
    # Both DUP slots reference the first-write analysis, never the later one.
    assert result.analyses[0].best_for == "FIRST ANALYSIS WINS"
    assert result.analyses[1].best_for == "FIRST ANALYSIS WINS"
    assert result.analyses[2].asin == "ASIN-3"


@pytest.mark.asyncio
async def test_placeholder_never_overwrites_valid_analysis(monkeypatch):
    """A later chunk returning a placeholder for a known asin must not replace valid data."""
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    monkeypatch.setattr(config, "RAG_BATCH_SIZE", 1)
    products = [make_product("ASIN-1"), make_product("ASIN-1")]

    valid = make_analysis_payload("ASIN-1", best_for="REAL ANALYSIS")
    placeholder_like = {
        "asin": "ASIN-1",
        "main_selling_points": [],
        "best_for": "Information unavailable",
        "review_highlights": {"overall_sentiment": "unknown", "positive": [], "negative": []},
        "warnings": [PLACEHOLDER_WARNING],
        "key_specs": [],
    }
    llm = FakeLLM(
        [
            json.dumps({"results": [valid]}),
            json.dumps({"results": [placeholder_like]}),
        ]
    )
    pipeline = RAGPipeline(llm)

    result = await pipeline.generate_batch_explanations("query", products, chunk_size=1)

    assert [a.asin for a in result.analyses] == ["ASIN-1", "ASIN-1"]
    assert result.analyses[0].best_for == "REAL ANALYSIS"
    assert result.analyses[1].best_for == "REAL ANALYSIS"


@pytest.mark.asyncio
async def test_missing_products_get_placeholders_in_order(monkeypatch):
    """Products the model never returns are filled with placeholders but keep their position."""
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    monkeypatch.setattr(config, "RAG_BATCH_SIZE", 3)
    products = [make_product("ASIN-1"), make_product("ASIN-2"), make_product("ASIN-3")]

    # Model only answers for ASIN-2.
    llm = FakeLLM([make_batch_response("ASIN-2")])
    pipeline = RAGPipeline(llm)

    result = await pipeline.generate_batch_explanations("query", products, chunk_size=3)

    assert result.interrupted is False
    assert [a.asin for a in result.analyses] == ["ASIN-1", "ASIN-2", "ASIN-3"]
    assert PLACEHOLDER_WARNING in (result.analyses[0].warnings or [])
    assert result.analyses[1].best_for == "QA engineers of ASIN-2"
    assert PLACEHOLDER_WARNING in (result.analyses[2].warnings or [])


# ---------------------------------------------------------------------------
# Cooperative cancellation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancellation_returns_completed_results_and_placeholders(monkeypatch):
    """After cancel: no new model calls; finished chunks kept; rest are marked placeholders."""
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    monkeypatch.setattr(config, "RAG_BATCH_SIZE", 2)
    products = [make_product(f"ASIN-{i}") for i in range(1, 7)]

    llm = FakeLLM(
        [
            make_batch_response("ASIN-1", "ASIN-2"),
            make_batch_response("ASIN-3", "ASIN-4"),
            make_batch_response("ASIN-5", "ASIN-6"),
        ]
    )

    import asyncio

    cancel_event = asyncio.Event()

    def cancel_after_first(call_index: int) -> None:
        # The first call is already in flight when this fires; the check before
        # the second call must then prevent any further model invocation.
        if call_index == 0:
            cancel_event.set()

    llm._on_invoke = cancel_after_first

    pipeline = RAGPipeline(llm)
    result = await pipeline.generate_batch_explanations(
        "query", products, chunk_size=2, is_cancelled=cancel_event.is_set
    )

    assert llm.call_count == 1, "no new model call may start after cancellation"
    assert result.interrupted is True
    assert result.warnings and "interrupted" in result.warnings[0].lower()
    assert [a.asin for a in result.analyses] == [f"ASIN-{i}" for i in range(1, 7)]

    # Completed chunk is preserved...
    assert result.analyses[0].best_for == "QA engineers of ASIN-1"
    assert result.analyses[1].best_for == "QA engineers of ASIN-2"
    # ...everything else is an interruption placeholder.
    for analysis in result.analyses[2:]:
        assert analysis.best_for == "Information unavailable"
        assert INTERRUPTED_PLACEHOLDER_WARNING in (analysis.warnings or [])
        assert analysis.review_highlights.overall_sentiment == "unknown"


@pytest.mark.asyncio
async def test_cancellation_check_runs_before_every_model_call(monkeypatch):
    """Pre-set cancellation must stop even the very first model call."""
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    monkeypatch.setattr(config, "RAG_BATCH_SIZE", 2)
    products = [make_product("ASIN-1"), make_product("ASIN-2")]

    llm = FakeLLM([make_batch_response("ASIN-1", "ASIN-2")])
    pipeline = RAGPipeline(llm)

    result = await pipeline.generate_batch_explanations(
        "query", products, chunk_size=2, is_cancelled=lambda: True
    )

    assert llm.call_count == 0
    assert result.interrupted is True
    assert all(
        INTERRUPTED_PLACEHOLDER_WARNING in (a.warnings or []) for a in result.analyses
    )


@pytest.mark.asyncio
async def test_cancellation_during_fallback_stops_remaining_products(monkeypatch):
    """Cancellation also applies inside per-product fallback loops."""
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    monkeypatch.setattr(config, "RAG_BATCH_SIZE", 2)
    products = [make_product("ASIN-1"), make_product("ASIN-2"), make_product("ASIN-3")]

    import asyncio

    cancel_event = asyncio.Event()

    def cancel_after_per_product_call(call_index: int) -> None:
        if call_index == 2:
            cancel_event.set()

    # Both batch attempts fail; the first per-product call succeeds, then cancel.
    llm = FakeLLM(
        [
            "not json",
            "still not json",
            make_batch_response("ASIN-1"),
        ],
        on_invoke=cancel_after_per_product_call,
    )
    pipeline = RAGPipeline(llm)

    result = await pipeline.generate_batch_explanations(
        "query", products, chunk_size=2, is_cancelled=cancel_event.is_set
    )

    assert result.interrupted is True
    assert result.analyses[0].best_for == "QA engineers of ASIN-1"
    assert INTERRUPTED_PLACEHOLDER_WARNING in (result.analyses[1].warnings or [])
    assert INTERRUPTED_PLACEHOLDER_WARNING in (result.analyses[2].warnings or [])


@pytest.mark.asyncio
async def test_in_flight_call_allowed_to_complete(monkeypatch):
    """A cancellation arriving while a call is in flight does not discard its result."""
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    monkeypatch.setattr(config, "RAG_BATCH_SIZE", 1)
    products = [make_product("ASIN-1"), make_product("ASIN-2")]

    import asyncio

    cancel_event = asyncio.Event()
    llm = FakeLLM(
        [make_batch_response("ASIN-1"), make_batch_response("ASIN-2")],
        on_invoke=lambda idx: cancel_event.set(),
    )
    pipeline = RAGPipeline(llm)

    result = await pipeline.generate_batch_explanations(
        "query", products, chunk_size=1, is_cancelled=cancel_event.is_set
    )

    # The first call completes and is kept; the second is never started.
    assert llm.call_count == 1
    assert result.analyses[0].best_for == "QA engineers of ASIN-1"
    assert INTERRUPTED_PLACEHOLDER_WARNING in (result.analyses[1].warnings or [])


@pytest.mark.asyncio
async def test_cancellation_works_in_sequential_non_batched_path(monkeypatch):
    """Cooperative cancellation must also gate the per-product sequential path."""
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", False)
    products = [make_product(f"ASIN-{i}") for i in range(1, 5)]

    import asyncio

    cancel_event = asyncio.Event()
    llm = FakeLLM(
        [make_batch_response(f"ASIN-{i}") for i in range(1, 5)],
        on_invoke=lambda idx: cancel_event.set(),
    )
    pipeline = RAGPipeline(llm)

    result = await pipeline.generate_batch_explanations(
        "query", products, is_cancelled=cancel_event.is_set
    )

    # First call completes (and its invoke hook flips the signal); every later
    # per-product check then blocks further model calls.
    assert llm.call_count == 1
    assert result.interrupted is True
    assert result.analyses[0].best_for == "QA engineers of ASIN-1"
    for analysis in result.analyses[1:]:
        assert INTERRUPTED_PLACEHOLDER_WARNING in (analysis.warnings or [])


# ---------------------------------------------------------------------------
# Chunk limits
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_oversized_product_becomes_own_chunk(monkeypatch):
    """A single product over RAG_MAX_PROMPT_TOKENS is never discarded or merged away."""
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    monkeypatch.setattr(config, "RAG_BATCH_SIZE", 3)
    # Budget comfortably fits one normal product (~230 tokens with reserved
    # overhead) but not two, and nowhere near the oversized product (~720).
    monkeypatch.setattr(config, "RAG_MAX_PROMPT_TOKENS", 600)

    normal = make_product("ASIN-1")
    huge = make_product("ASIN-2", description="x" * 4000)
    other = make_product("ASIN-3")
    products = [normal, huge, other]

    pipeline = RAGPipeline(FakeLLM([]))
    # The pipeline snapshots limits at construction; assert against the same
    # budget explicitly so the test does not depend on snapshot timing.
    pipeline.max_prompt_tokens = 600
    chunks = pipeline._chunk_products(products, chunk_size=3)

    sizes = [len(chunk) for chunk in chunks]
    assert sizes == [1, 1, 1], f"oversized product must be isolated, got chunk sizes {sizes}"
    flat = [p["asin"] for chunk in chunks for p in chunk]
    assert flat == ["ASIN-1", "ASIN-2", "ASIN-3"]
    # Both limits respected: no chunk over the count cap...
    assert all(len(chunk) <= 3 for chunk in chunks)

    # ...and end-to-end the oversized product still gets analyzed via its own call.
    llm = FakeLLM(
        [
            make_batch_response("ASIN-1"),
            make_batch_response("ASIN-2"),
            make_batch_response("ASIN-3"),
        ]
    )
    pipeline = RAGPipeline(llm)
    pipeline.max_prompt_tokens = 600
    result = await pipeline.generate_batch_explanations("query", products, chunk_size=3)
    assert [a.asin for a in result.analyses] == ["ASIN-1", "ASIN-2", "ASIN-3"]
    assert llm.call_count == 3
    assert result.interrupted is False


@pytest.mark.asyncio
async def test_chunk_respects_batch_size_and_token_budget(monkeypatch):
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    monkeypatch.setattr(config, "RAG_BATCH_SIZE", 2)
    monkeypatch.setattr(config, "RAG_MAX_PROMPT_TOKENS", 100_000)
    products = [make_product(f"ASIN-{i}") for i in range(1, 5)]

    pipeline = RAGPipeline(FakeLLM([]))
    chunks = pipeline._chunk_products(products, chunk_size=2)
    assert [len(c) for c in chunks] == [2, 2]


# ---------------------------------------------------------------------------
# Non-cancellation failures must still surface
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_non_cancellation_exception_propagates(monkeypatch):
    """Only cancellation is handled gracefully; other exceptions must not be swallowed."""
    monkeypatch.setattr(config, "RAG_BATCHING_ENABLED", True)
    products = [make_product("ASIN-1")]

    class ExplodingLLM(FakeLLM):
        async def _agenerate(self, prompts, stop=None, **kwargs):  # type: ignore[override]
            raise RuntimeError("vertex backend down")

    pipeline = RAGPipeline(ExplodingLLM([]))
    with pytest.raises(RuntimeError, match="vertex backend down"):
        await pipeline.generate_batch_explanations("query", products)
