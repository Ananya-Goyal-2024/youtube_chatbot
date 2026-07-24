"""
RAG engine for the YouTube chatbot.

This module packages the whole notebook pipeline (steps 1-7d) into two
reusable functions:

    fetch_transcript(video_id)  -> str          (steps 1)
    build_chain(video_id)       -> a RAG chain   (steps 2-7d)

The expensive resources (embedding model + LLM) are loaded ONCE at import
time, so they are reused across every request instead of being rebuilt.
"""

from dotenv import load_dotenv

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load GROQ_API_KEY from the .env file in the project root
load_dotenv()


# ---------------------------------------------------------------------------
# Expensive resources: created ONCE when this module is imported, then reused.
# Loading the embedding model or LLM per-request would be slow and wasteful.
# ---------------------------------------------------------------------------
_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2,
)

_prompt = PromptTemplate(
    template="""You are a helpful assistant. Answer the question using ONLY the
context below. If the context does not contain the answer, say you don't know.
Always answer in English, even if the context is in another language.

Context:
{context}

Question: {question}

Answer:""",
    input_variables=["context", "question"],
)


class NoTranscriptError(Exception):
    """Raised when a video has no usable transcript (disabled / none / unavailable)."""
    pass


def fetch_transcript(video_id: str, prefer_languages=("en", "en-US", "en-GB")) -> str:
    """Fetch a YouTube transcript as one plain-text string.

    Prefers English but falls back to whatever transcript the video has.
    Raises NoTranscriptError (instead of crashing) when nothing is available,
    so callers can return a clean error message to the user.
    """
    ytt_api = YouTubeTranscriptApi()

    try:
        transcript_list = ytt_api.list(video_id)
    except TranscriptsDisabled:
        raise NoTranscriptError("Captions are disabled for this video.")
    except VideoUnavailable:
        raise NoTranscriptError("This video is unavailable.")

    # try preferred (English) languages first
    try:
        transcript = transcript_list.find_transcript(list(prefer_languages))
    except NoTranscriptFound:
        # fall back to the first available transcript of any language
        transcript = next(iter(transcript_list), None)
        if transcript is None:
            raise NoTranscriptError("No transcripts available for this video.")

    fetched = transcript.fetch()
    return " ".join(snippet.text for snippet in fetched)


def _format_docs(docs) -> str:
    """Merge retrieved Document objects into one context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain(video_id: str):
    """Run the full indexing pipeline for a video and return a ready RAG chain.

    Steps: fetch transcript -> chunk -> embed -> FAISS -> retriever -> chain.
    Call chain.invoke("your question") on the returned object.
    """
    # 1. fetch transcript
    transcript = fetch_transcript(video_id)

    # 2. split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    # 3 + 4. embed chunks and store in FAISS
    vector_store = FAISS.from_documents(chunks, _embeddings)

    # 5 + 6. retriever (similarity search)
    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )

    # 7a-7d. augmentation + generation, wired into one LCEL chain
    setup = RunnableParallel(
        {
            "context": retriever | _format_docs,
            "question": RunnablePassthrough(),
        }
    )
    rag_chain = setup | _prompt | _llm | StrOutputParser()
    return rag_chain


# ---------------------------------------------------------------------------
# Quick standalone test: run `uv run python backend/rag.py` from the project root
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_video_id = "YXkOdWBwqaA"  # the rate-limiting video you verified in the notebook
    print(f"Building chain for video: {test_video_id} ...")
    chain = build_chain(test_video_id)
    print("Chain ready.\n")

    print("Q: What is fixed window counting?")
    print("A:", chain.invoke("What is fixed window counting?"))
    print()
    print("Q: What HTTP status code is returned when rate limited?")
    print("A:", chain.invoke("What HTTP status code is returned when rate limited?"))
