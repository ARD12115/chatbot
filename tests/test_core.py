import os
import sys
import tempfile
import time
import pathlib

sys.path.insert(0, os.path.dirname(__file__))

from chatbot import LLMManager, AllBackendsFailedError
from chatbot import LLMResponse as ChatResponse
from chatbot import SessionMemory
from chatbot import SessionAuth
from chatbot import SYSTEM_PROMPT


class FakeBackend:
    """Stand-in LLM backend for manager failover tests."""

    def __init__(self, name: str, should_fail: bool = False):
        self.name = name
        self.should_fail = should_fail
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        if self.should_fail:
            raise RuntimeError("backend down")
        return ChatResponse(content=f"reply from {self.name}", model=self.name, usage={})

    def chat_stream(self, messages, **kwargs):
        self.calls += 1
        if self.should_fail:
            raise RuntimeError("backend down")
        yield f"chunk from {self.name}"

    def is_available(self):
        return not self.should_fail

    def get_models(self):
        return [self.name]


def test_memory_session_crud(tmp_path):
    db = tmp_path / "chatbot.db"
    mem = SessionMemory(db_path=str(db))

    sid = mem.new_session()
    assert mem.session_exists(sid)
    assert not mem.session_exists("does-not-exist")

    mem.add_turn(session_id=sid, role="user", content="hello")
    mem.add_turn(session_id=sid, role="assistant", content="hi")

    history = mem.get_history(session_id=sid)
    assert [h["role"] for h in history] == ["user", "assistant"]
    assert history[0]["content"] == "hello"

    sessions = mem.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == sid
    assert sessions[0]["turn_count"] == 2


def test_auth_token_ttl_and_revoke():
    auth = SessionAuth(secret_key="test-secret", token_ttl=1)
    sid = "sess-1"
    token = auth.create_token(sid)

    assert auth.verify_token(token) == sid
    assert auth.verify_token("bad-token") is None

    auth.revoke_token(token)
    assert auth.verify_token(token) is None

    # Expired token
    auth2 = SessionAuth(secret_key="x", token_ttl=0)
    t = auth2.create_token(sid)
    time.sleep(0.05)
    assert auth2.verify_token(t) is None


def test_llm_manager_failover():
    primary = FakeBackend("nim", should_fail=True)
    fallback = FakeBackend("openrouter", should_fail=False)
    mgr = LLMManager(backends=[primary, fallback])

    resp = mgr.complete("say hi")
    assert resp == "chunk from openrouter"
    assert primary.calls == 1
    assert fallback.calls == 1


def test_llm_manager_all_fail():
    mgr = LLMManager(
        backends=[FakeBackend("a", True), FakeBackend("b", True)]
    )
    try:
        mgr.complete("say hi")
        assert False, "expected AllBackendsFailedError"
    except AllBackendsFailedError:
        pass


def test_llm_manager_returns_first_healthy():
    primary = FakeBackend("nim", should_fail=False)
    fallback = FakeBackend("openrouter", should_fail=False)
    mgr = LLMManager(backends=[primary, fallback])

    resp = mgr.complete("say hi")
    assert resp == "chunk from nim"
    assert primary.calls == 1
    assert fallback.calls == 0


def test_token_bucket_check_rate_limits():
    from chatbot import TokenBucket

    bucket = TokenBucket(max_requests=2, window_seconds=60)
    assert bucket.check() is True
    assert bucket.check() is True
    assert bucket.check() is False


def test_ask_rejects_over_long_message():
    from chatbot import NIMChatbot

    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "chatbot.db"
        bot = NIMChatbot(db_path=str(db_path))
        sid = bot.memory.new_session()
        try:
            bot.ask("x" * 8193, sid)
            assert False, "expected ValueError"
        except ValueError as e:
            assert "Message too long" in str(e)


def test_domain_changes_system_prompt():
    from chatbot import NIMChatbot

    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "chatbot.db"
        bot = NIMChatbot(db_path=str(db_path))
        sid = bot.memory.new_session()
        # Mock the LLM stream so we don't hit the real NIM API.
        bot.llm_manager.chat_stream = lambda messages, **kwargs: iter(["ok"])
        bot.ask("hi", sid, domain="health")
        health_prompt = bot.history[0]["content"]
        bot.history = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        bot.ask("hi", sid, domain="eng")
        eng_prompt = bot.history[0]["content"]
        assert health_prompt != eng_prompt
        assert "healthcare domain" in health_prompt
        assert "engineering domain" in eng_prompt
