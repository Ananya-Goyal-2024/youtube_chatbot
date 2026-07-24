// Phase E: wire the popup to the FastAPI backend.
// Flow on "Ask": load the video once (index it), then ask the question.

const BACKEND = "http://127.0.0.1:8000";

const statusEl = document.getElementById("status");
const askBtn = document.getElementById("askBtn");
const answerEl = document.getElementById("answer");
const questionEl = document.getElementById("question");

let videoId = null; // the video currently open in the tab
let loadedVideoId = null; // the video the backend has already indexed

// Pull the "v" parameter out of a YouTube watch URL.
function getVideoIdFromUrl(url) {
  try {
    const u = new URL(url);
    if (u.hostname.includes("youtube.com")) {
      return u.searchParams.get("v");
    }
    return null;
  } catch {
    return null;
  }
}

// Detect the video ID when the popup opens.
chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
  videoId = getVideoIdFromUrl(tabs[0].url);
  statusEl.textContent = videoId
    ? `Video detected: ${videoId}`
    : "Not a YouTube video. Open a video, then reopen this.";
});

// Call POST /load to index the video (only needed once per video).
async function loadVideo(id) {
  const res = await fetch(`${BACKEND}/load`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ video_id: id }),
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || "Failed to load video.");
  }
  loadedVideoId = id;
}

// Call POST /ask to get an answer for a question.
async function askQuestion(id, question) {
  const res = await fetch(`${BACKEND}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ video_id: id, question: question }),
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || "Failed to get an answer.");
  }
  const data = await res.json();
  return data.answer;
}

askBtn.addEventListener("click", async () => {
  const question = questionEl.value.trim();

  if (!videoId) {
    answerEl.textContent = "No video detected. Open a YouTube video first.";
    return;
  }
  if (!question) {
    answerEl.textContent = "Please type a question.";
    return;
  }

  askBtn.disabled = true;
  answerEl.textContent = "";

  try {
    // Index the video the first time we ask about it.
    if (loadedVideoId !== videoId) {
      statusEl.textContent = "Indexing video... (first time can take a few seconds)";
      await loadVideo(videoId);
    }
    statusEl.textContent = `Video ready: ${videoId}`;

    answerEl.textContent = "Thinking...";
    const answer = await askQuestion(videoId, question);
    answerEl.textContent = answer;
  } catch (e) {
    answerEl.textContent = "Error: " + e.message;
  } finally {
    askBtn.disabled = false;
  }
});
