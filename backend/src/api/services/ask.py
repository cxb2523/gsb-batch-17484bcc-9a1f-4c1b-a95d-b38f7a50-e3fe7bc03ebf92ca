"""問答服務：adaptive 複雜度分派 + 混合/多查詢檢索（可選精排）+ 串流生成。

重用 bot 的檢索堆疊，但以 Store 介面為底（SQLite/FAISS 與 Postgres/pgvector
都能跑）。LLM 可注入替身，離線測試不打外部服務。
"""
import threading

from src import config
from src.agent.adaptive_rag import classify_complexity
from src.llm.groq_client import GroqClient, build_context_query
from src.rag.query_transform import QueryTransformer
from src.rag.retrievers.hybrid import HybridRetriever
from src.rag.retrievers.multi_query import MultiQueryRetriever
from src.utils.logger import get_logger


class _StoreVectorAdapter:
    """讓 HybridRetriever 能吃 Store 介面（.papers 與 .search_scored）。"""

    def __init__(self, store):
        self._store = store

    @property
    def papers(self):
        return self._store.all_papers()

    def search_scored(self, query, k=4, where=None, rerank=True):
        return self._store.search_scored(query, k=k, where=where, rerank=rerank)


class AskService:
    def __init__(self, store, llm=None, reranker=None):
        self.logger = get_logger(self.__class__.__name__)
        self.store = store
        self._llm = llm
        self._lock = threading.Lock()
        adapter = _StoreVectorAdapter(store)
        self.hybrid = HybridRetriever(adapter)
        self._reranker = reranker
        self._transformer = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = GroqClient()
        return self._llm

    @property
    def transformer(self):
        if self._transformer is None:
            self._transformer = QueryTransformer(self.llm)
        return self._transformer

    @property
    def reranker(self):
        if self._reranker is None and config.RERANK_ENABLED:
            from src.rag.retrievers.reranker import CrossEncoderReranker
            self._reranker = CrossEncoderReranker()
        return self._reranker

    def _simple_search(self, question, k=4):
        with self._lock:
            self.hybrid.index()
            hits = self.hybrid.retrieve(question, k=k)
        return [p for p, _ in hits]

    def _multi_search(self, question, k=4):
        with self._lock:
            self.hybrid.index()
            retriever = MultiQueryRetriever(self.transformer, self.hybrid.retrieve)
            if self.reranker is not None:
                cands = retriever.search(question, k=max(k * 3, 10))
                return [p for p, _ in self.reranker.rerank(question, cands, k=k)]
            return retriever.search(question, k=k)

    def retrieve(self, question, k=4, paper_ids=None, history=None):
        """adaptive：none 不檢索、simple 混合檢索、complex 多查詢（+可選精排）。

        paper_ids 不為 None 時只在該範圍內檢索（專案或指定論文）。
        history 不為空時先把最近對話壓縮進查詢，讓「那它的缺點呢？」這類
        追問也能檢索到相關論文；複雜度分類看到的是合併後的查詢。
        合併查詢檢索失敗時回退用原問題重試，不拋錯、不回空答案路徑。
        """
        query = self.retrieval_query(question, history)
        if paper_ids is not None:
            return self._scoped_search(query, paper_ids, k=k,
                                       fallback_query=question)
        if self.store.count_papers() == 0:
            return []
        try:
            return self._adaptive_search(query, k=k)
        except Exception as e:
            # 查詢改寫、embedding 或索引失敗：用原問題再試一次，仍失敗才放棄
            self.logger.error(f"合併查詢檢索失敗，回退原問題：{e}")
            if query == question:
                return []
            try:
                return self._adaptive_search(question, k=k)
            except Exception:
                self.logger.exception("原問題檢索也失敗")
                return []

    def _adaptive_search(self, query, k=4):
        """依複雜度分派檢索；分類器看的是（已合併歷史的）完整查詢。

        只有注入過 LLM 時才讓 LLM 參與分類，避免離線/未設定金鑰時誤打外部服務；
        LLM 不可用時 classify_complexity 自身會回退啟發式。
        """
        level = classify_complexity(query, llm=self._llm)
        if level == "none":
            return []
        if level == "complex":
            return self._multi_search(query, k=k)
        return self._simple_search(query, k=k)

    def _scoped_search(self, question, paper_ids, k=4, fallback_query=None):
        """限定範圍的檢索：使用者已經挑好文獻，不做複雜度分派，一律檢索。

        先在範圍內做混合檢索；若命中不足 k 篇（例如問題用詞和摘要差很遠），
        用範圍內其餘論文補滿，確保回答一定建立在使用者指定的文獻上。
        合併查詢失敗時以 fallback_query（原問題）重試一次。
        """
        allowed = list(dict.fromkeys(paper_ids))
        if not allowed:
            return []
        allowed_set = set(allowed)
        try:
            hits = self._scope_hits(question, allowed_set, k)
        except Exception as e:
            self.logger.error(f"範圍檢索失敗，回退原問題：{e}")
            if not fallback_query or fallback_query == question:
                return []
            try:
                hits = self._scope_hits(fallback_query, allowed_set, k)
            except Exception:
                # 原路徑也失敗：不拋錯，交給後續補滿邏輯（或直接回空）
                self.logger.exception("原問題範圍檢索也失敗")
                hits = []
        papers = [p for p, _ in hits]
        if len(papers) < k:
            seen = {p["id"] for p in papers}
            for pid in allowed:
                if len(papers) >= k:
                    break
                if pid not in seen and (p := self.store.get_paper(pid)):
                    papers.append(p)
        return papers[:k]

    def _scope_hits(self, question, allowed_set, k):
        with self._lock:
            self.hybrid.index()
            return self.hybrid.retrieve(question, k=k, fetch=max(50, k * 5),
                                        where=lambda p: p.get("id") in allowed_set)

    @staticmethod
    def citations(papers):
        """整理給前端的引用 payload。"""
        return [
            {
                "id": p.get("id"),
                "title": p.get("title", ""),
                "link": p.get("link", ""),
                "published": p.get("published", ""),
                "authors": p.get("authors", ""),
            }
            for p in papers
        ]

    def stream(self, question, papers, history=None):
        """逐字產生回答；history 為同一對話先前的訊息。"""
        yield from self.llm.stream_answer(question, papers, history=history)

    @staticmethod
    def retrieval_query(question, history):
        """追問常省略主詞（「那它的缺點呢？」），把最近對話壓縮進檢索查詢。

        實作在 GroqClient.build_context_query：只取最近若干輪、逐則與整條查詢
        都截斷；無歷史時原樣回傳問題。
        """
        return build_context_query(question, history)


_service = None
_service_lock = threading.Lock()


def get_ask_service():
    global _service
    with _service_lock:
        if _service is None:
            from src.store import get_store
            _service = AskService(get_store())
    return _service


def set_ask_service(service):
    """測試注入；回傳先前實例。"""
    global _service
    prev, _service = _service, service
    return prev
