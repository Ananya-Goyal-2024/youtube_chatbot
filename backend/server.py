"""
FastAPI server for the YouTube chatbot.

Exposes the RAG engine (rag.py) as two HTTP endpoints that the Chrome
extension will call:

    POST /load  { video_id }            -> index a video, cache its chain
    POST /ask   { video_id, question }  -> answer a question about it

Run from the project root:
    uv run uvicorn backend.server:app --reload
Then open http://127.0.0.1:8000/docs to test it in the browser.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.rag import build_chain, NoTranscriptError

app = FastAPI(title="YouTube Chatbot API")

# ---------------------------------------------------------------------------
# CORS: browsers/extensions block calls to a different origin unless the
# server explicitly allows them. "*" allows all origins (fine for development;
# we can tighten this to just our extension's ID later).
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory cache: video_id -> ready RAG chain.
# We index a video ONCE (in /load) and reuse its chain for every question,
# so /ask never re-embeds. Lives only while the server is running.
# ---------------------------------------------------------------------------
_chains = {}


# ---- request body shapes (FastAPI validates incoming JSON against these) ----
class LoadRequest(BaseModel):
    video_id: str


class AskRequest(BaseModel):
    video_id: str
    question: str


@app.get("/")
def health():
    """Simple health check so you can confirm the server is up."""
    return {"status": "ok"}


@app.post("/load")
def load(req: LoadRequest):
    """Index a video: build its RAG chain and cache it under the video_id."""
    try:
        chain = build_chain(req.video_id)
    except NoTranscriptError as e:
        # graceful: no captions -> clean 400 error, not a 500 crash
        raise HTTPException(status_code=400, detail=str(e))

    _chains[req.video_id] = chain
    return {"status": "ready", "video_id": req.video_id}


@app.post("/ask")
def ask(req: AskRequest):
    """Answer a question using the cached chain for that video."""
    chain = _chains.get(req.video_id)
    if chain is None:
        raise HTTPException(
            status_code=404,
            detail="Video not loaded yet. Call /load first.",
        )

    answer = chain.invoke(req.question)
    return {"answer": answer}
