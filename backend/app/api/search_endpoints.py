# app/api/search_endpoints.py
import asyncio
import logging
from typing import Dict, List

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.app.core.rag_pipeline import RAGPipeline  # Changed to absolute import
from backend.app.core.search_service import SearchService  # Changed to absolute import
from backend.app.dependencies import get_rag_pipeline_dep, get_search_service_dep  # Updated dependency import
from backend.app.schemas.llm_outputs import ProductAnalysis
from backend.app.schemas.search import ProductReview, ProductSearchResult, SearchResponse

router = APIRouter()
logger = logging.getLogger(__name__)

# How often the endpoint polls the ASGI receive channel for client disconnects
# while the RAG pipeline is running. Short enough to feel prompt, long enough to
# avoid busy-looping on a non-blocking check. Tests may monkeypatch this to 0
# for deterministic, timing-independent scheduling.
_DISCONNECT_POLL_SECONDS = 0.02


async def _watch_client_disconnect(request: Request, cancel_event: asyncio.Event) -> None:
    """Set ``cancel_event`` as soon as the client disconnects.

    The ASGI spec allows a single task to consume the receive channel, but
    FastAPI's request parsing already owns it. Starlette's
    ``Request.is_disconnected`` performs a non-blocking peek (a cancelled
    CancelScope around ``receive``) and caches the outcome, so we poll that
    cheap, safe helper. The watcher is always cancelled when the pipeline
    finishes, meaning it never outlives the request handler.
    """
    try:
        while not cancel_event.is_set():
            if await request.is_disconnected():
                logger.info("Client disconnected; signalling cooperative cancellation")
                cancel_event.set()
                return
            await asyncio.sleep(_DISCONNECT_POLL_SECONDS)
    except asyncio.CancelledError:
        # Normal shutdown when the pipeline completed before any disconnect.
        raise


# app/api/search_endpoints.py
@router.get("/search", response_model=SearchResponse)
async def hybrid_search(
    request: Request,
    query: str,
    products_k: int = 3,
    search_service: SearchService = Depends(get_search_service_dep),
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline_dep),
):
    logger.info("Entering hybrid_search endpoint")
    try:
        search_results = await search_service.search_products(query, products_k)

        cancel_event = asyncio.Event()
        watcher = asyncio.create_task(
            _watch_client_disconnect(request, cancel_event),
            name="search-disconnect-watcher",
        )
        try:
            batch_result = await rag_pipeline.generate_batch_explanations(
                query, search_results, is_cancelled=cancel_event.is_set
            )
        finally:
            if not watcher.done():
                watcher.cancel()
            try:
                await watcher
            except asyncio.CancelledError:
                # Normal shutdown when the pipeline completed before any disconnect.
                logger.debug("Disconnect watcher cancelled after pipeline completion")
            except Exception:  # noqa: BLE001 - watcher failure must never mask pipeline results
                logger.exception("Disconnect watcher failed; ignoring")

        analyses = batch_result.analyses
        analysis_map: Dict[str, ProductAnalysis] = {
            analysis.asin: analysis for analysis in analyses if analysis.asin
        }

        response_items: List[ProductSearchResult] = []
        for product in search_results:
            asin = product.get("asin") or "unknown"
            reviews_payload = [
                ProductReview(
                    content=review.get("content", ""),
                    rating=review.get("rating"),
                    verified_purchase=review.get("verified_purchase"),
                    user_id=review.get("user_id"),
                    timestamp=review.get("timestamp"),
                    similarity=review.get("similarity"),
                    has_rating=review.get("has_rating"),
                )
                for review in product.get("reviews", [])
            ]

            response_items.append(
                ProductSearchResult(
                    asin=asin,
                    product_title=product.get("product_title", ""),
                    cleaned_item_description=product.get("cleaned_item_description", ""),
                    product_categories=product.get("product_categories", ""),
                    similarity=product.get("similarity"),
                    avg_rating=product.get("avg_rating"),
                    rating_count=product.get("rating_count"),
                    displayed_rating=product.get("displayed_rating"),
                    combined_score=product.get("combined_score"),
                    reviews=reviews_payload,
                    analysis=analysis_map.get(asin),
                )
            )

        # A cancelled/interrupted request still returns 200 with whatever
        # analyses completed; the interruption is reflected in the payload.
        # Non-cancellation exceptions are not caught here and surface as 500.
        return SearchResponse(
            query=query,
            count=len(response_items),
            results=response_items,
            interrupted=batch_result.interrupted,
            warnings=list(batch_result.warnings),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"API error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Add this to search_endpoints.py
@router.get("/test")
async def test_endpoint():
    logger.info("Test endpoint called")
    return {"status": "ok", "message": "API is responding correctly"}
