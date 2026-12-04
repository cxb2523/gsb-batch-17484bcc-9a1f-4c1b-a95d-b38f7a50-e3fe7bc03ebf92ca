"""GroqClient 多金鑰輪替：限流冷卻、跳過、恢復、全冷卻不崩潰。離線。"""
import httpx
import pytest

from src.llm.groq_client import GroqClient
from src.llm.key_rotator import KeyRotator


def _rate_limit_error():
    request = httpx.Request("POST", "http://groq.test/v1/chat/completions")
    response = httpx.Response(
        429, request=request, json={"error": {"message": "rate limit exceeded"}}
    )
    from openai import RateLimitError
    return RateLimitError("rate limit exceeded", response=response,
                          body={"error": {"message": "rate limit exceeded"}})


class _FakeCompletions:
    def __init__(self, key, behavior):
        self.key = key
        self.behavior = behavior          # dict: key -> "ok" | "429"
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.behavior.get(self.key) == "429":
            raise _rate_limit_error()
        if kwargs.get("stream"):
            return iter([])

        class _Msg:
            content = " ok "

        class _Choice:
            message = _Msg()

        class _Resp:
            choices = [_Choice()]

        return _Resp()


class _FakeChat:
    def __init__(self, completions):
        self.completions = completions


class _FakeOpenAI:
    def __init__(self, key, behavior):
        self.key = key
        self.chat = _FakeChat(_FakeCompletions(key, behavior))


def _client(keys, behavior, cooldown=60, clock=None):
    rotator = KeyRotator(keys, cooldown=cooldown, now=(clock or (lambda: 0)))
    client = GroqClient.__new__(GroqClient)
    from src.utils.logger import get_logger
    client.logger = get_logger("test")
    client.model = "test-model"
    client.rotator = rotator
    client._clients = {k: _FakeOpenAI(k, behavior) for k in keys}
    # 不可先呼叫 rotator.next()：那會推進輪替指標，讓第一次 _create 跳過第一把
    client.client = client._clients[keys[0]]
    return client


def _completions(client, key):
    return client._clients[key].chat.completions


def test_rate_limited_key_is_cooled_and_skipped():
    behavior = {"k1": "429", "k2": "ok", "k3": "ok"}
    client = _client(["k1", "k2", "k3"], behavior)
    # rotator 從 k1 開始：第一次呼叫就撞到限流，應自動換 k2 成功
    client._create(model="m", messages=[])
    assert client.rotator.wait_time("k1") > 0          # k1 已進冷卻
    assert client.rotator.wait_time("k2") == 0
    assert _completions(client, "k1").calls == 1
    assert _completions(client, "k2").calls == 1
    # 後續呼叫持續跳過冷卻中的 k1：用新客戶端（重置輪替計數）驗證 k1 不會被選
    fresh = _client(["k1", "k2", "k3"], behavior)
    fresh.rotator._blocked = dict(client.rotator._blocked)
    fresh._create(model="m", messages=[])
    assert _completions(fresh, "k1").calls == 0        # 冷卻中，輪詢直接略過
    assert _completions(fresh, "k2").calls == 1


def test_cooled_key_rejoins_rotation_after_cooldown():
    clock = [0]
    behavior = {"k1": "429", "k2": "ok"}
    client = _client(["k1", "k2"], behavior, cooldown=10, clock=lambda: clock[0])
    client._create(model="m", messages=[])
    k1_calls_before = _completions(client, "k1").calls
    assert k1_calls_before == 1
    # 冷卻期間 k1 一律被跳過
    clock[0] = 9
    client._create(model="m", messages=[])
    assert _completions(client, "k1").calls == k1_calls_before
    # 冷卻結束：k1 重新納入輪替（此時把它改成可用）
    behavior["k1"] = "ok"
    clock[0] = 11
    assert not client.rotator.all_blocked()
    recovered = False
    for _ in range(6):
        client._create(model="m", messages=[])
        if _completions(client, "k1").calls > k1_calls_before:
            recovered = True
            break
    assert recovered                                   # 恢復後 k1 真的再次被呼叫


def test_all_keys_blocked_picks_earliest_recovering_instead_of_crashing():
    clock = [0]
    behavior = {"k1": "429", "k2": "429"}
    client = _client(["k1", "k2"], behavior, cooldown=30, clock=lambda: clock[0])
    # 兩把都被限流：_create 不應崩潰，最後用最早恢復者再試一次後把例外丟出
    with pytest.raises(Exception):
        client._create(model="m", messages=[])
    assert client.rotator.all_blocked() is True
    # 等待時間取的是最早恢復者（30 秒），而非無限等待
    assert client.rotator.wait_time() == 30
    # 時間推進到冷卻結束，金鑰自動回到輪替
    clock[0] = 31
    assert client.rotator.all_blocked() is False
    behavior["k2"] = "ok"
    client._create(model="m", messages=[])            # 不再拋錯
    assert _completions(client, "k2").calls >= 1


def test_non_rate_limit_errors_propagate_and_do_not_cool_keys():
    class BoomCompletions(_FakeCompletions):
        def create(self, **kwargs):
            raise ConnectionError("network down")

    client = _client(["k1"], {"k1": "ok"})
    client._clients["k1"].chat.completions = BoomCompletions("k1", {"k1": "ok"})
    with pytest.raises(ConnectionError):
        client._create(model="m", messages=[])
    assert client.rotator.all_blocked() is False      # 不是限流就不冷卻


def test_batch_summarize_keeps_going_through_rate_limits():
    """模擬批次摘要：高頻呼叫輪番撞限流，輪替讓整批不被單一金鑰卡死。"""
    behavior = {"k1": "ok", "k2": "ok", "k3": "ok"}
    client = _client(["k1", "k2", "k3"], behavior, cooldown=100)
    # 前兩次呼叫後把 k1、k2 接連標記限流，模擬免費額度逐一把金鑰打爆
    results = []
    for i in range(6):
        if i == 2:
            client.rotator.mark_rate_limited("k1")
        if i == 3:
            client.rotator.mark_rate_limited("k2")
        try:
            results.append(client._chat("s", f"paper-{i}", max_tokens=10))
        except Exception:
            results.append(None)
    # k3 仍健康，整批沒有任何一次失敗
    assert results == ["ok"] * 6
    assert _completions(client, "k3").calls >= 1


def test_stream_answer_never_returns_empty_when_llm_fails():
    client = _client(["k1"], {"k1": "ok"})

    class EmptyStream(_FakeCompletions):
        def create(self, **kwargs):
            return iter([])                          # 上游回了空串流

    client._clients["k1"].chat.completions = EmptyStream("k1", {"k1": "ok"})
    out = "".join(client.stream_answer(
        "q", [{"id": "p1", "title": "t", "abstract": "a", "link": "l"}]))
    assert out.strip()                               # 絕不回空答案
