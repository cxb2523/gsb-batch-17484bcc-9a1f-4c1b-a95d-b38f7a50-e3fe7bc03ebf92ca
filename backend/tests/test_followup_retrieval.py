"""多輪追問檢索：歷史合併查詢、複雜度分類看到合併查詢、失敗回退原問題。

全部離線：用 FakeEmbedder + 真實 SqliteFaissStore，LLM 以 stub 注入，
不打任何外部服務。
"""
import pytest

from src.api.services import ask as ask_module
from src.llm.groq_client import (
    CONTEXT_CHARS_PER_MSG,
    CONTEXT_QUERY_CHARS,
    CONTEXT_TURNS,
    build_context_query,
)
from src.store.sqlite_faiss import SqliteFaissStore


# ---- build_context_query：純函式行為 ----

def test_no_history_returns_question_unchanged():
    assert build_context_query("GraphRAG 是什麼？", None) == "GraphRAG 是什麼？"
    assert build_context_query("任何問題", []) == "任何問題"


def test_followup_merges_recent_user_and_assistant_turns():
    history = [
        {"role": "user", "content": "介紹 GraphRAG 的架構"},
        {"role": "assistant", "content": "GraphRAG 會先抽取實體再建知識圖譜。"},
    ]
    q = build_context_query("那它的缺點呢？", history)
    # 追問本身、上一輪的問題與回答都要進檢索查詢
    assert q.endswith("那它的缺點呢？")
    assert "GraphRAG" in q and "缺點" in q and "知識圖譜" in q


def test_context_query_is_bounded_in_turns_and_chars():
    # 每則訊息用獨特且短的標記：重點驗證「只取最近 CONTEXT_TURNS 輪」與整條長度上限
    old = [{"role": "user" if i % 2 == 0 else "assistant",
            "content": f"OLDMSG{i}"}
           for i in range(CONTEXT_TURNS * 4)]
    recent = [{"role": "user", "content": "RECENT_TOPIC_X"},
              {"role": "assistant", "content": "RECENT_ANSWER_Y"}]
    q = build_context_query("最新追問", old + recent)
    assert len(q) <= CONTEXT_QUERY_CHARS
    # 最近幾輪的內容保留、最早的訊息被排除（注意 OLDMSG1 是 OLDMSG10 的子串，要比對詞邊界）
    assert "RECENT_TOPIC_X" in q and "最新追問" in q
    tokens = set(q.replace("最新追問", "").split())
    assert "OLDMSG0" not in tokens and "OLDMSG1" not in tokens
    assert CONTEXT_CHARS_PER_MSG > 0


def test_context_query_truncates_oversized_message():
    # 單則訊息過長時逐則截斷，整條查詢不會超過上限
    history = [{"role": "user", "content": "X" * (CONTEXT_CHARS_PER_MSG * 5)}]
    q = build_context_query("q", history)
    assert len(q) <= CONTEXT_QUERY_CHARS


def test_non_chat_roles_are_ignored():
    history = [
        {"role": "system", "content": "你是助手"},
        {"role": "user", "content": ""},
        {"role": "user", "content": "RAG 介紹"},
    ]
    assert build_context_query("再說一次", history) == "RAG 介紹 再說一次"


# ---- AskService.retrieve：端到端離線鏈路 ----

class _RecordingLLM:
    """記下分類時看到的查詢；_chat 一律回 simple，避免觸發 multi-query 改寫。"""

    def __init__(self):
        self.seen_queries = []

    def _chat(self, system, user, **kwargs):
        self.seen_queries.append(user)
        return "simple"


@pytest.fixture
def service(tmp_path, fake_embedder):
    store = SqliteFaissStore(db_path=tmp_path / "fu.db", embedder=fake_embedder)
    papers = [
        {"id": "g1", "title": "GraphRAG architecture and knowledge graph",
         "abstract": "GraphRAG builds a knowledge graph from entities",
         "link": "https://e.com/g1"},
        {"id": "g2", "title": "GraphRAG limitations and drawbacks",
         "abstract": "GraphRAG shortcomings: high indexing cost and scalability limits",
         "link": "https://e.com/g2"},
        {"id": "p1", "title": "protein folding with diffusion",
         "abstract": "biology structure prediction",
         "link": "https://e.com/p1"},
    ]
    store.upsert_papers(papers)
    store.index_papers(papers)
    svc = ask_module.AskService(store)
    yield store, svc
    store.close()


def test_followup_retrieves_relevant_papers_from_history_context(service):
    store, svc = service
    llm = _RecordingLLM()
    svc._llm = llm
    history = [
        {"role": "user", "content": "介紹 GraphRAG architecture"},
        {"role": "assistant", "content": "GraphRAG 會抽取實體建立 knowledge graph。"},
    ]
    # 本輪問題本身完全沒有主詞，只靠歷史語境才能查到 GraphRAG 文獻
    hits = svc.retrieve("那它的缺點呢？", k=2, history=history)
    ids = {p["id"] for p in hits}
    assert "g2" in ids or "g1" in ids           # 命中的是 GraphRAG 論文而非生物論文
    assert "p1" not in ids
    # 複雜度分類看到的必須是合併後的查詢，而不是只有「那它的缺點呢？」
    assert llm.seen_queries, "分類器應被呼叫並看到合併查詢"
    classified = llm.seen_queries[0]
    assert "GraphRAG" in classified and "缺點" in classified


def test_first_question_without_history_uses_plain_question(service):
    store, svc = service
    hits = svc.retrieve("protein folding diffusion", k=1)
    assert [p["id"] for p in hits] == ["p1"]


def test_followup_without_new_papers_still_searches_from_history(service):
    store, svc = service
    history = [{"role": "user", "content": "GraphRAG limitations drawbacks"}]
    # 即便這一輪沒有「新論文」可帶，有歷史就仍要基於歷史檢索，而不是直接得到空清單
    hits = svc.retrieve("再講詳細一點", k=2, history=history)
    assert hits and {"g1", "g2"} & {p["id"] for p in hits}


def test_retrieval_failure_falls_back_to_original_question(service, monkeypatch):
    store, svc = service
    calls = []

    def boom(query, k=4):
        calls.append(query)
        raise RuntimeError("embedding service down")

    # 合併查詢路徑（含 fallback 的原問題重試）都失敗時：不拋錯，回空清單
    monkeypatch.setattr(svc, "_adaptive_search", boom)
    history = [{"role": "user", "content": "GraphRAG"}]
    assert svc.retrieve("缺點", k=2, history=history) == []
    # 第一次用合併查詢、第二次退回原問題
    assert len(calls) == 2
    assert "GraphRAG" in calls[0] and calls[1] == "缺點"


def test_fallback_succeeds_with_original_question(service, monkeypatch):
    store, svc = service
    real = svc._simple_search

    def flaky(query, k=4):
        if "GraphRAG" in query:
            raise RuntimeError("merged query pipeline down")
        return real(query, k=k)

    monkeypatch.setattr(svc, "_adaptive_search", flaky)
    history = [{"role": "user", "content": "GraphRAG architecture"}]
    # 合併查詢爆掉，但原問題「protein...」這類直白查詢可走原路成功
    hits = svc.retrieve("protein folding diffusion", k=1, history=history)
    assert [p["id"] for p in hits] == ["p1"]


def test_scoped_retrieval_failure_also_falls_back(service, monkeypatch):
    store, svc = service
    attempts = []

    def boom(question, allowed_set, k):
        attempts.append(question)
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(svc, "_scope_hits", boom)
    # 補滿路徑也模擬成取不到論文，專注驗證「回退原問題且不拋錯」
    monkeypatch.setattr(store, "get_paper", lambda pid: None)
    history = [{"role": "user", "content": "GraphRAG"}]
    hits = svc.retrieve("缺點", k=2, paper_ids=["g1", "g2"], history=history)
    assert hits == []
    # 第一次用合併查詢（含歷史）、第二次退回原問題
    assert len(attempts) == 2
    assert "GraphRAG" in attempts[0] and attempts[1] == "缺點"


def test_classifier_unavailable_falls_back_to_heuristic(service):
    store, svc = service

    class BoomLLM:
        def _chat(self, *a, **k):
            raise RuntimeError("llm down")

    svc._llm = BoomLLM()
    # 分類 LLM 不可用時退回啟發式：這句含 compare -> complex，仍應完成檢索不拋錯
    hits = svc.retrieve("compare GraphRAG and protein approaches", k=3)
    assert isinstance(hits, list)
