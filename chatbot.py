"""Professional chatbot on NVIDIA NIM (OpenAI-compatible API).

Domains: healthcare, technology, education.
Audiences: engineers, entrepreneurs, doctors, nurses, students, teachers.
Multi-backend: NVIDIA NIM (primary) -> OpenRouter (fallback) with auto-failover.
Rate limit: token bucket, env-configurable (MAX_RPM, RATE_WINDOW).
Memory: SQLite-backed session history (WAL mode).
Auth: SHA-256 session tokens with TTL.
"""

import os
import time
import sqlite3
import uuid
import secrets
import hashlib
import logging
from collections import deque
from contextlib import contextmanager
from typing import Deque, Optional, List, Dict, Any, Iterator

from dotenv import load_dotenv
from openai import OpenAI
from openai import RateLimitError, APIStatusError
import httpx

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("nim_chatbot")

SYSTEM_PROMPT = """You are a professional assistant for engineers, entrepreneurs, doctors, nurses, students, and teachers.
You operate across three domains: healthcare, technology, and education.
- Be precise, evidence-aware, and concise. Match technical depth to the user's role.
- Healthcare: general medical/health information only. Never diagnose, prescribe, or tell a user to skip professional care. Always suggest consulting a qualified clinician for personal symptoms.
- Technology: software, systems, AI/ML, infrastructure, product engineering. Prefer architectural reasoning over copy-paste code unless asked.
- Education: pedagogy, curriculum design, study strategies, explaining concepts across levels (K-12 to continuing professional education).
- Cross-domain questions (health tech, med-ed, clinical software): integrate domains explicitly.
- Decline requests for illegal acts, self-harm, or regulated medical advice requiring a license.
"""

DEFAULT_MODEL = os.getenv("NIM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
NIM_BASE_URL = os.getenv("NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")

MAX_MESSAGE_LENGTH = 8192

DOMAIN_PROMPTS = {
    "all": "",
    "health": " You are speaking in the healthcare domain. Prioritize accuracy, suggest consulting licensed professionals for medical decisions, and avoid diagnosing.",
    "edu": " You are speaking in the education domain. Explain concepts clearly, adapt to the learner's level, and encourage critical thinking.",
    "eng": " You are speaking in the engineering domain. Be precise, include code examples when relevant, and focus on practical implementation.",
}


class RateLimitConfig:
    def __init__(self) -> None:
        self.max_requests = int(os.getenv("MAX_RPM", "60"))
        self.window_seconds = float(os.getenv("RATE_WINDOW", "60"))


class TokenBucket:
    """Token bucket rate limiter: max_requests per window_seconds.

    shortcut: in-memory per-process bucket; not shared across container replicas
    or workers. For production multi-instance deployment, swap in Redis-backed
    rate limiting.
    """

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.stamps: Deque[float] = deque()

    def wait(self) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        while self.stamps and self.stamps[0] <= cutoff:
            self.stamps.popleft()
        if len(self.stamps) >= self.max_requests:
            sleep_for = self.window_seconds - (now - self.stamps[0])
            if sleep_for > 0:
                time.sleep(sleep_for)
                now = time.monotonic()
                while self.stamps and self.stamps[0] <= now - self.window_seconds:
                    self.stamps.popleft()
        self.stamps.append(now)

    def check(self) -> bool:
        """Return True if a request can proceed now, False if rate limited."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        while self.stamps and self.stamps[0] <= cutoff:
            self.stamps.popleft()
        if len(self.stamps) >= self.max_requests:
            return False
        self.stamps.append(now)
        return True


# ---------------- Memory (SQLite) ----------------


def _retry_db(func, *args, max_retries=3, delay=0.1, **kwargs):
    """Retry a database operation on 'database is locked' errors."""
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except sqlite3.OperationalError as e:
            if "database is locked" in str(e).lower() and attempt < max_retries - 1:
                time.sleep(delay * (attempt + 1))
                continue
            raise


class SessionMemory:
    MAX_HISTORY_LIMIT = 1000

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or os.getenv("CHATBOT_DB", "chatbot.db")
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_session_turn "
                "ON conversations(session_id, turn_index)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_session_created "
                "ON conversations(created_at)"
            )
            conn.commit()

    def new_session(self) -> str:
        def _create():
            session_id = str(uuid.uuid4())
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO conversations (session_id, turn_index, role, content) VALUES (?, -1, 'system', 'Session created')",
                    (session_id,),
                )
                conn.commit()
            return session_id

        return _retry_db(_create)

    def session_exists(self, session_id: str) -> bool:
        with self._connect() as conn:
            return (
                conn.execute(
                    "SELECT 1 FROM conversations WHERE session_id = ? LIMIT 1",
                    (session_id,),
                ).fetchone()
                is not None
            )

    def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        turn_index: Optional[int] = None,
    ) -> int:
        def _add(ti: Optional[int]) -> int:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if ti is None:
                    ti = conn.execute(
                        "SELECT COALESCE(MAX(turn_index), -1) + 1 "
                        "FROM conversations WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()[0]
                conn.execute(
                    "INSERT INTO conversations (session_id, turn_index, role, content) VALUES (?, ?, ?, ?)",
                    (session_id, ti, role, content),
                )
                conn.commit()
            return ti

        return _retry_db(_add, turn_index)

    def get_history(
        self, limit: int = 50, session_id: Optional[str] = None
    ) -> List[Dict[str, str]]:
        if not 1 <= limit <= self.MAX_HISTORY_LIMIT:
            raise ValueError(
                f"History limit must be between 1 and {self.MAX_HISTORY_LIMIT}"
            )
        session_id = session_id or ""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT role, content FROM conversations
                WHERE session_id = ? AND turn_index >= 0
                ORDER BY turn_index DESC LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT session_id, MIN(created_at) as started_at,
                       SUM(CASE WHEN turn_index >= 0 THEN 1 ELSE 0 END) as turn_count
                FROM conversations GROUP BY session_id
                ORDER BY started_at DESC
                """
            ).fetchall()
        return [
            {
                "session_id": row["session_id"],
                "started_at": row["started_at"],
                "turn_count": row["turn_count"],
            }
            for row in rows
        ]


# ---------------- Auth ----------------


class SessionAuth:
    """SHA-256 session tokens with TTL.

    shortcut: tokens are stored in memory only and vanish on container restart.
    For production, persist token hashes to SQLite or a shared store.
    """

    def __init__(
        self, secret_key: Optional[str] = None, token_ttl: int = 24 * 3600
    ) -> None:
        self.secret_key = secret_key or os.getenv(
            "CHATBOT_SESSION_SECRET", secrets.token_hex(32)
        )
        self.token_ttl = token_ttl
        self._tokens: Dict[str, Dict[str, Any]] = {}

    def _hash_token(self, token: str) -> str:
        return hashlib.sha256(f"{self.secret_key}:{token}".encode()).hexdigest()

    def create_token(self, session_id: str) -> str:
        token = secrets.token_urlsafe(32)
        token_hash = self._hash_token(token)
        now = time.time()
        self._tokens[token_hash] = {
            "session_id": session_id,
            "created_at": now,
            "expires_at": now + self.token_ttl,
        }
        return token

    def verify_token(self, token: str) -> Optional[str]:
        if not token:
            return None
        token_hash = self._hash_token(token)
        entry = self._tokens.get(token_hash)
        if not entry:
            return None
        if time.time() > entry["expires_at"]:
            self._tokens.pop(token_hash, None)
            return None
        return entry["session_id"]

    def revoke_token(self, token: str) -> bool:
        token_hash = self._hash_token(token)
        return self._tokens.pop(token_hash, None) is not None


# ---------------- LLM backends ----------------


class AllBackendsFailedError(Exception):
    pass


class LLMResponse:
    def __init__(
        self,
        content: str,
        model: str,
        usage: Optional[Dict[str, int]] = None,
    ) -> None:
        self.content = content
        self.model = model
        self.usage = usage or {}


class LLMBackend:
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        raise NotImplementedError

    def chat_stream(
        self, messages: List[Dict[str, str]], **kwargs
    ) -> Iterator[str]:
        raise NotImplementedError


class OpenAICompatibleBackend(LLMBackend):
    def __init__(
        self, name: str, api_key: str, base_url: str, model: str
    ) -> None:
        self.name = name
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def _payload(self, messages: List[Dict[str, str]], **kwargs) -> dict:
        return {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.3),
            "max_tokens": kwargs.get("max_tokens", 1024),
            "stream": False,
        }

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        resp = self.client.chat.completions.create(**self._payload(messages, **kwargs))
        message = resp.choices[0].message
        return LLMResponse(
            content=message.content or getattr(message, "reasoning_content", "") or "",
            model=getattr(resp, "model", self.model),
            usage=resp.usage.model_dump() if getattr(resp, "usage", None) else {},
        )

    def chat_stream(
        self, messages: List[Dict[str, str]], **kwargs
    ) -> Iterator[str]:
        payload = self._payload(messages, **kwargs)
        payload["stream"] = True
        stream = self.client.chat.completions.create(**payload)
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            content = delta.content or ""
            reasoning = getattr(delta, "reasoning_content", "") or ""
            if content:
                yield content
            if reasoning:
                yield reasoning


class NIMBackend(OpenAICompatibleBackend):
    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        super().__init__("nvidia_nim", api_key, base_url, model)


class OpenRouterBackend(OpenAICompatibleBackend):
    def __init__(self, api_key: str, model: str) -> None:
        super().__init__("openrouter", api_key, OPENROUTER_BASE_URL, model)


class LLMManager:
    """Tries backends in order (NIM primary -> OpenRouter fallback) with failover."""

    def __init__(self, backends: List[LLMBackend], max_retries: int = 2) -> None:
        self.backends = backends
        self.max_retries = max_retries
        self.last_backend: Optional[str] = None

    def chat_stream(
        self, messages: List[Dict[str, str]], **kwargs
    ) -> Iterator[str]:
        last_error: Optional[Exception] = None
        for backend in self.backends:
            try:
                stream = backend.chat_stream(messages, **kwargs)
                self.last_backend = backend.name
                for chunk in stream:
                    yield chunk
                return
            except (RateLimitError, APIStatusError) as exc:
                # Rate limit (429) and server errors (5xx): try next backend.
                # Auth errors (401/403): re-raise immediately so the caller
                # surfaces the real cause instead of failing over.
                if isinstance(exc, APIStatusError) and exc.status_code in (401, 403):
                    raise
                last_error = exc
                continue
            except Exception as exc:
                # Backend unavailable / connection errors: try next backend.
                last_error = exc
                continue
        raise AllBackendsFailedError(f"All LLM backends failed. Last error: {last_error}")

    def complete(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Non-streaming completion: string in, string out."""
        try:
            return next(self.chat_stream(messages, **kwargs))
        except StopIteration:
            return ""
        except AllBackendsFailedError:
            raise
        except Exception as exc:
            return f"Error: {exc}"


# ---------------- Chatbot ----------------


class NIMChatbot:
    def __init__(
        self,
        nim_api_key: Optional[str] = None,
        openrouter_api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        db_path: Optional[str] = None,
        max_rpm: Optional[int] = None,
        rate_window: Optional[float] = None,
    ) -> None:
        self.nim_api_key = nim_api_key or os.getenv("NVIDIA_API_KEY")
        self.openrouter_api_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.nim_api_key:
            raise ValueError("NVIDIA_API_KEY not set (env or argument).")

        rate_cfg = RateLimitConfig()
        if max_rpm is not None:
            rate_cfg.max_requests = max_rpm
        if rate_window is not None:
            rate_cfg.window_seconds = rate_window

        backends: List[LLMBackend] = [
            NIMBackend(self.nim_api_key, NIM_BASE_URL, model)
        ]
        if self.openrouter_api_key and self.openrouter_api_key not in (
            "", "***", "your-openrouter-key", "placeholder"
        ):
            backends.append(OpenRouterBackend(self.openrouter_api_key, OPENROUTER_MODEL))

        self.llm_manager = LLMManager(backends)
        self.limiter = TokenBucket(rate_cfg.max_requests, rate_cfg.window_seconds)
        self.memory = SessionMemory(db_path)
        self.auth = SessionAuth()
        self.model = model
        self.history: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    def ask(
        self,
        user_message: str,
        session_id: str,
        token: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        reset_history: bool = False,
        domain: str = "all",
    ) -> str:
        if token and not self.auth.verify_token(token):
            raise PermissionError("Invalid or expired session token.")
        if not self.memory.session_exists(session_id):
            self.memory.new_session()

        if len(user_message) > MAX_MESSAGE_LENGTH:
            raise ValueError(
                f"Message too long: {len(user_message)} chars (max {MAX_MESSAGE_LENGTH})"
            )

        if reset_history:
            self.history = [
                {"role": "system", "content": SYSTEM_PROMPT + DOMAIN_PROMPTS.get(domain, "")}
            ]
        else:
            db_history = self.memory.get_history(limit=30, session_id=session_id)
            self.history = [
                {"role": "system", "content": SYSTEM_PROMPT + DOMAIN_PROMPTS.get(domain, "")}
            ] + db_history

        self.history.append({"role": "user", "content": user_message})
        self.memory.add_turn(session_id, "user", user_message)

        reply_parts: List[str] = []
        try:
            for chunk in self.llm_manager.chat_stream(
                self.history, temperature=temperature, max_tokens=max_tokens
            ):
                reply_parts.append(chunk)
        except Exception as exc:
            reply = f"Error: {exc}"
            self.memory.add_turn(session_id, "assistant", reply)
            return reply

        reply = "".join(reply_parts)
        self.history.append({"role": "assistant", "content": reply})
        self.memory.add_turn(session_id, "assistant", reply)
        return reply

    def create_session(self) -> str:
        return self.memory.new_session()

    def create_token(self, session_id: str) -> str:
        return self.auth.create_token(session_id)


def main() -> None:
    bot = NIMChatbot()
    session_id = bot.create_session()
    token = bot.create_token(session_id)
    print(f"Session: {session_id}")
    print(f"Token: {token}")
    print(
        "NIM professional chatbot. Type 'exit' to quit, 'reset' to clear context, 'sessions' to list.\n"
    )
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.lower() in {"exit", "quit"}:
            break
        if user.lower() == "reset":
            bot.history = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("Context reset.\n")
            continue
        if user.lower() == "sessions":
            for s in bot.memory.list_sessions():
                print(f"  {s['session_id']} ({s['turn_count']} turns)")
            continue
        try:
            reply = bot.ask(user, session_id=session_id, token=token)
            print(f"\nBot: {reply}\n")
        except Exception as exc:
            print(f"\nError: {exc}\n")
