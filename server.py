"""FastAPI web layer over NIMChatbot.

Endpoints:
  POST /chat        - send a message, get a reply
  POST /sessions    - create a new session + auth token
  GET  /sessions    - list all sessions
  GET  /sessions/{id}/history - conversation history for a session
  GET  /health      - health check
"""

import os
import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from chatbot import NIMChatbot

app = FastAPI(title="NIM Professional Chatbot")

# Ensure data directory exists for SQLite
os.makedirs(os.path.dirname(os.getenv("CHATBOT_DB", "chatbot.db")) or ".", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("jarvis_chatbot")
# Restrict to specific origins if deploying more widely.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

bot = None


def get_bot() -> NIMChatbot:
    global bot
    if bot is None:
        bot = NIMChatbot()
    return bot


class ChatRequest(BaseModel):
    message: str
    session_id: str
    token: str | None = None
    domain: str = "all"


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    backend: str | None = None


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    bot = get_bot()
    if not bot.limiter.check():
        retry_after = int(bot.limiter.window_seconds)
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )
    if req.token and not bot.auth.verify_token(req.token):
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    if not bot.memory.session_exists(req.session_id):
        bot.memory.new_session()
    reply = bot.ask(req.message, req.session_id, token=req.token, domain=req.domain)
    return ChatResponse(
        reply=reply,
        session_id=req.session_id,
        backend=bot.llm_manager.last_backend,
    )


@app.post("/sessions")
def create_session():
    bot = get_bot()
    sid = bot.create_session()
    token = bot.create_token(sid)
    return {"session_id": sid, "token": token}


@app.get("/sessions")
def list_sessions():
    return {"sessions": get_bot().memory.list_sessions()}


@app.get("/sessions/{session_id}/history")
def get_history(session_id: str):
    bot = get_bot()
    if not bot.memory.session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"history": bot.memory.get_history(session_id=session_id)}


@app.get("/health")
def health():
    bot = get_bot()
    # Lightweight dependency probe: read-only check that SQLite is writable.
    try:
        with bot.memory._connect() as conn:
            conn.execute("SELECT 1 FROM conversations LIMIT 1")
        db_ok = True
    except Exception:
        db_ok = False
    return {"status": "ok" if db_ok else "degraded", "db": db_ok}


app.mount("/", StaticFiles(directory="static", html=True), name="static")
