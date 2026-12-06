# RAG-Based AI Teaching Assistant

Ask a question about a programming course and get an answer grounded in the instructor's own words, together with the exact video and timestamp it came from.

The assistant answers from **course video transcripts** using Retrieval-Augmented Generation (RAG). It runs fully locally: embeddings and the language model are served by Ollama, vectors are stored in ChromaDB, and the interface is a React app talking to a FastAPI backend.

> **Knowledge base:** 8 videos (about 63 minutes) from the _Sigma Web Development_ course, split into **1,923 timestamped transcript chunks**.

---

## Contents

- [How it works](#how-it-works)
- [Features](#features)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Quick start](#quick-start)
- [Rebuilding the knowledge base from videos](#rebuilding-the-knowledge-base-from-videos)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Further reading](#further-reading)

---

## How it works

```mermaid
flowchart TD
    Q[Learner question] --> N{"When / where / introduced?<br/>(regex match)"}
    N -- yes --> K[Keyword search over all chunks<br/>earliest mention, chronological]
    N -- no --> R[Semantic retrieval<br/>BGE-M3, top 10 chunks]
    K -- no match --> R
    R --> E[Context expansion<br/>neighbouring chunks, ±10 s]
    E --> D[Duplicate + overlap removal]
    D --> C[LLM relevance filtering<br/>batches of 10]
    C --> S{Context sufficient?<br/>Llama 3.2 judge}
    S -- yes --> G[Llama 3.2 generates grounded answer]
    S -- no --> F[Fallback: not available in course material]
    K --> A[Answer + sources]
    G --> A
    F --> A
```

1. **Navigation shortcut.** Questions that ask _when_ or _where_ a topic is taught are answered by plain Python, not the LLM: the rarest meaningful word in the question is searched across every chunk and the earliest mention is reported. If nothing matches, the normal pipeline takes over.
2. **Retrieve.** The question is embedded with BGE-M3 and the 10 nearest chunks are fetched from ChromaDB.
3. **Expand.** Each hit is widened with chunks from the same video within 10 seconds either side, so explanations are not cut mid-thought.
4. **Clean.** Exact duplicates and repeated sentences are removed.
5. **Filter.** Llama 3.2 picks which of the remaining chunks are useful for the question.
6. **Judge.** A structured-output check decides whether the remaining context can answer the question.
7. **Answer.** If sufficient, Llama 3.2 answers using only that context. Otherwise a fixed fallback message is returned.
8. **Cite.** Every response carries source cards: video number, title, start and end time, and the transcript excerpt.

## Features

- Natural-language Q&A over course transcripts, with answers restricted to retrieved context
- Semantic search with BGE-M3 embeddings (1024 dimensions) in a persistent ChromaDB store
- Context expansion, de-duplication, overlap removal and LLM-based context filtering
- Context-sufficiency check before generation, with a fallback for out-of-scope questions
- Deterministic, hallucination-free handling of "when / where is X taught?" questions
- Source references with video title, number, `mm:ss` timestamps and excerpts
- 100% local inference, with no API keys and no data leaving your machine
- Retrieval evaluation suite (Precision, Recall, MRR, Hit Rate, context reduction)

## Tech stack

| Layer             | Technology                                                                                |
| ----------------- | ----------------------------------------------------------------------------------------- |
| Frontend          | React 19, Vite, Tailwind CSS 4, Axios, React Icons                                        |
| Backend           | Python, FastAPI, Uvicorn, Pydantic                                                        |
| RAG orchestration | LangChain (`langchain-core`, `langchain-classic`, `langchain-ollama`, `langchain-chroma`) |
| Embeddings        | BGE-M3 via Ollama                                                                         |
| Vector database   | ChromaDB (collection `sigma_web_development`)                                             |
| Language model    | Llama 3.2 via Ollama (temperature 0)                                                      |
| Media pipeline    | FFmpeg (audio extraction), OpenAI Whisper `large-v2` (transcription)                      |

## Project structure

```text
RAG-LangChain-Teaching-Assistant/
├── backend/
│   ├── main.py                       # FastAPI app: GET /, POST /ask
│   ├── evaluation_dataset.json       # 12 hand-annotated evaluation questions
│   ├── src/
│   │   ├── config.py                 # Paths, collection name, model names
│   │   ├── preprocessing_01.py       # FFmpeg audio extraction + Whisper transcription
│   │   ├── document_loader_02.py     # Transcript JSON -> LangChain Documents
│   │   ├── embeddings_03.py          # BGE-M3 embedding helpers
│   │   ├── vectorstore_04.py         # Create / load the ChromaDB store
│   │   ├── retriever_05.py           # Semantic retrieval, expansion, keyword search
│   │   ├── rag_chain_06.py           # Orchestration, prompts, navigation path
│   │   ├── context_checker_07.py     # Context-sufficiency evaluator
│   │   └── context_optimizer_08.py   # Dedup, overlap removal, LLM filtering
│   ├── tests/
│   │   ├── evaluate_retrieval.py             # Baseline evaluation (top-5)
│   │   ├── evaluate_optimized_retrieval.py   # Full-pipeline evaluation
│   │   ├── validate_evaluation_dataset.py    # Prints transcript text for each annotation
│   │   ├── retrieval_results.json
│   │   ├── optimized_retrieval_results.json
│   │   └── test_*.py                         # Manual smoke scripts
│   └── data/
│       ├── jsons/                    # Transcripts (included)
│       ├── vectorstore/              # ChromaDB (generated, git-ignored)
│       ├── audios/                   # Extracted audio (git-ignored)
│       └── videos/                   # Source videos (git-ignored)
├── frontend/
│   ├── src/                          # App.jsx, main.jsx, index.css
│   ├── index.html
│   └── package.json
├── requirements.txt
├── README.md
└── Report.md                         # Full technical report
```

## Prerequisites

| Requirement                  | Notes                                                                                   |
| ---------------------------- | --------------------------------------------------------------------------------------- |
| Python 3.10+                 | Use a version supported by the packages in `requirements.txt` (versions are not pinned) |
| Node.js and npm              | For the React frontend                                                                  |
| [Ollama](https://ollama.com) | Must be running locally                                                                 |
| FFmpeg                       | Only needed to rebuild the knowledge base from videos                                   |

Pull the two models once:

```bash
ollama pull bge-m3
ollama pull llama3.2
```

## Quick start

The repository already contains the transcripts. The vector store is git-ignored, so you build it once locally.

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/yashpal0502/RAG-LangChain-Teaching-Assistant.git
cd RAG-LangChain-Teaching-Assistant

python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\Activate.ps1       # Windows PowerShell
# .venv\Scripts\activate           # Windows cmd
```

### 2. Install backend dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Build the vector store (once)

With Ollama running, embed all 1,923 chunks into ChromaDB:

```bash
python -m backend.src.vectorstore_04
```

This writes the `sigma_web_development` collection to `backend/data/vectorstore/`. Run it from the project root, because the modules use package-relative imports.

### 4. Configure and install the frontend

The frontend reads the API address from an environment variable. Create `frontend/.env`:

```bash
echo "VITE_API_URL=http://127.0.0.1:8000" > frontend/.env
cd frontend && npm install && cd ..
```

Without this file, requests go to `undefined/ask` and every question fails.

### 5. Run

Terminal 1, from the project root:

```bash
python -m uvicorn backend.main:app --reload
```

Terminal 2:

```bash
cd frontend
npm run dev
```

| Service              | URL                        |
| -------------------- | -------------------------- |
| Frontend             | http://localhost:5173      |
| API                  | http://127.0.0.1:8000      |
| Interactive API docs | http://127.0.0.1:8000/docs |

Try: _"What is the difference between var and let in JavaScript?"_ or _"At what timestamp does the instructor introduce Tailwind CSS?"_

> The first request after startup is slower because Ollama loads the models, and each normal question makes several LLM calls (filtering, judging, answering).

## Rebuilding the knowledge base from videos

Only needed if you want to use your own course videos.

1. Put videos in `backend/data/videos/`.
2. Extract audio:
   ```bash
   python -m backend.src.preprocessing_01
   ```
   Audio is saved as `<number>_<title>.mp3`. The name must follow this pattern, because transcription splits the filename at the first underscore to get the video number and title.
3. Transcribe. In `preprocessing_01.py`, the `transcribe_audio()` call under `__main__` is commented out. Uncomment it and run the script again. Whisper `large-v2` is used with `language="hi"` and `task="translate"`, so **Hindi speech is translated into English text**. Change these arguments for other languages.
4. Move or generate the transcript JSON files into `backend/data/jsons/`, then rebuild the store with the command from step 3 of the quick start. Delete the old `backend/data/vectorstore/` folder first so that stale chunks do not remain.

Each transcript file has this shape:

```json
{
  "chunks": [
    {
      "number": "55",
      "title": "JavaScript Variables...",
      "start": 4.88,
      "end": 8.84,
      "text": "..."
    }
  ],
  "text": "full transcript"
}
```

## API reference

### `GET /`

Health check.

```json
{ "message": "RAG Teaching Assistant API is running" }
```

### `POST /ask`

**Request**

```json
{ "question": "What are React Hooks?" }
```

**Response**

```json
{
  "question": "What are React Hooks?",
  "answer": "React Hooks are functions that let ...",
  "sources": [
    {
      "video_title": "Hooks & State in React _ Sigma Web Development Course - Tutorial #107",
      "video_number": "107",
      "start_time": "02:33",
      "end_time": "02:42",
      "content": "transcript excerpt ..."
    }
  ]
}
```

| Status | Meaning                                                                           |
| ------ | --------------------------------------------------------------------------------- |
| `200`  | Answer returned, which may be the "not available in the course material" fallback |
| `400`  | Empty or whitespace-only question                                                 |
| `500`  | Backend error, for example Ollama not running or the vector store missing         |

Times are formatted `mm:ss`, or `hh:mm:ss` for videos longer than an hour.

## Configuration

| Setting                | Where                   | Value                   |
| ---------------------- | ----------------------- | ----------------------- |
| Embedding model        | `backend/src/config.py` | `bge-m3`                |
| Language model         | `backend/src/config.py` | `llama3.2`              |
| Chroma collection      | `backend/src/config.py` | `sigma_web_development` |
| Initial retrieval `k`  | `rag_chain_06.py`       | `10`                    |
| Expansion window       | `retriever_05.py`       | `10` seconds            |
| Filtering batch size   | `rag_chain_06.py`       | `10`                    |
| API address (frontend) | `frontend/.env`         | `VITE_API_URL`          |
| Allowed CORS origin    | `backend/main.py`       | `http://localhost:5173` |

If you serve the frontend from another origin, add it to `allow_origins` in `backend/main.py`.

## Evaluation

Retrieval quality is measured on a small hand-annotated dataset (`backend/evaluation_dataset.json`): **10 semantic questions**, **1 navigation question** and **1 out-of-context question**. A retrieved chunk counts as relevant if its time span overlaps an annotated source interval in the same video.

Run from the project root, with Ollama running and the vector store built:

```bash
python backend/tests/evaluate_retrieval.py              # baseline, top-5
python backend/tests/evaluate_optimized_retrieval.py    # full pipeline
```

### Baseline: ChromaDB similarity search, k = 5

| Metric      | Result |
| ----------- | ------ |
| Precision@5 | 0.2200 |
| Recall@5    | 0.1879 |
| MRR@5       | 0.4000 |
| Hit Rate@5  | 0.5000 |

### Optimized: expansion, de-duplication, overlap removal and filtering

| Metric                         | Result |
| ------------------------------ | ------ |
| Mean final-context precision   | 0.0962 |
| Mean final-context recall      | 0.3788 |
| MRR@5 (raw similarity ranking) | 0.4000 |
| Final-context hit rate         | 0.8000 |
| Mean context reduction         | 75.99% |

Context shrinks from about 78 chunks after expansion to about 19 after filtering, and the hit rate rises from 5 of 10 to 8 of 10 questions. This suggests that expansion recovers relevant chunks that top-5 search misses.

### Navigation keyword search

One test question, with keyword hit rate and earliest-source accuracy both 1.0. One question cannot support a general claim.

### How to read these numbers

- Baseline Precision@5 and optimized final-context precision have **different denominators** (fixed 5 versus a variable final set). They are not comparable, and the optimized figure does not show a precision regression.
- Optimized MRR is computed on the raw similarity ranking, so it equals the baseline MRR by construction.
- With 10 questions, one question moves a metric by 10 points. Treat these as experimental results, not performance guarantees.
- The committed `backend/tests/retrieval_results.json` was produced by an earlier version of the baseline script (older field names, different aggregates). Re-run `evaluate_retrieval.py` to refresh it. `optimized_retrieval_results.json` matches the figures above.

Full methodology, per-question results and failure analysis are in [`Report.md`](Report.md).

## Known limitations

- **Sources on fallback.** When the judge says the context is insufficient, the fallback message is still shown together with the retrieved passages, which may be unrelated. Sources should be hidden in that case.
- **Judge reliability.** The sufficiency check is a small local LLM. It has returned `sufficient = true` alongside an explanation saying the topic was not covered.
- **Broad navigation trigger.** The _when/where_ detector is a regular expression. A question such as "When should I use `const`?" can be routed to keyword search instead of the LLM.
- **"Earliest" is relative to the corpus.** Navigation answers report the earliest mention among the 8 included videos only.
- **No video filtering.** A question that names a video ("the factorial exercise in video 65") is not restricted to that video during retrieval.
- **Translated transcripts.** Text comes from Whisper's Hindi-to-English translation, so wording errors in transcripts propagate to answers.
- **Small evaluation set.** 12 questions, and answer faithfulness is not yet evaluated separately from retrieval.
- **Local only.** Requires Ollama and both models on the host. Dependencies in `requirements.txt` are unpinned.

## Roadmap

- Hide or filter sources when the answer is the fallback message
- Validate that the judge's `sufficient` flag and `reason` agree
- Detect video references in questions and filter retrieval by video number
- Tighten the navigation trigger, and evaluate more navigation questions
- Grow the evaluation set and add answer-faithfulness and correctness evaluation
- Pin dependency versions and add a one-command data and vector-store setup
- Add a `frontend/.env.example`

## Further reading

[`Report.md`](Report.md) covers the architecture, pipeline parameters, evaluation method and results, validation, and design trade-offs in detail.

## Notes

- Keep model names and paths in `backend/src/config.py` consistent with the models you have pulled.
- Never commit `.env` files, virtual environments, or large generated media. The `.gitignore` already excludes them.
- Keep the transcript JSON files. They are the source of truth for rebuilding the vector store.
