# Project Report: RAG-Based AI Teaching Assistant

|                     |                                                                                     |
| ------------------- | ----------------------------------------------------------------------------------- |
| **Project type**    | Retrieval-Augmented Generation (RAG) web application                                |
| **Knowledge base**  | _Sigma Web Development_ course: 8 videos, about 63 minutes, 1,923 transcript chunks |
| **Backend**         | Python, FastAPI, LangChain                                                          |
| **Frontend**        | React, Vite, Tailwind CSS                                                           |
| **Embeddings**      | BGE-M3 (1024 dimensions) via Ollama                                                 |
| **Vector database** | ChromaDB                                                                            |
| **Language model**  | Llama 3.2 via Ollama                                                                |
| **Transcription**   | OpenAI Whisper `large-v2` (Hindi speech translated to English)                      |

---

## Contents

1. [Abstract](#abstract)
2. [Introduction](#1-introduction)
3. [System Architecture](#2-system-architecture)
4. [Knowledge-Base Preparation](#3-knowledge-base-preparation)
5. [The RAG Pipeline](#4-the-rag-pipeline)
6. [Implementation](#5-implementation)
7. [Retrieval Evaluation](#6-retrieval-evaluation)
8. [Testing and Validation](#7-testing-and-validation)
9. [Limitations and Known Issues](#8-limitations-and-known-issues)
10. [Future Work](#9-future-work)
11. [Conclusion](#10-conclusion)
12. [Appendices](#appendices)

---

## Abstract

This project builds a teaching assistant that answers learner questions from the transcripts of course videos instead of from a language model's general knowledge. Videos are converted to audio, transcribed with timestamps, split into about 1,900 short chunks, embedded with BGE-M3 and stored in ChromaDB.

At question time, a FastAPI backend retrieves semantically similar chunks, widens them with neighbouring transcript text, removes duplicated content, and uses Llama 3.2 to keep only the chunks that help answer the question. A second model call judges whether what remains is sufficient. If it is, Llama 3.2 writes an answer restricted to that context; if not, the system returns a fixed "not available in the course material" message. Questions asking _when_ or _where_ a topic is taught bypass the language model and are answered by a deterministic keyword search so that video numbers and timestamps are never invented. A React interface shows the answer with source cards (video, timestamps, excerpt).

Retrieval was evaluated on 12 manually annotated questions. Baseline top-5 semantic search reached a hit rate of 0.50 and an MRR of 0.40. The full pipeline reached a final-context hit rate of 0.80 while cutting the context passed to the model by 75.99% on average, at the cost of lower precision because the final set is variable-sized and the annotated relevant intervals are short. Testing also exposed concrete weaknesses, notably an unreliable sufficiency judge and irrelevant sources shown beside fallback answers. The source issue has since been fixed (Section 4.9); the remaining weaknesses are analysed in Section 8.

---

## 1. Introduction

### 1.1 Motivation

Course videos are slow to search. Finding the minute where an instructor explains `let` versus `const` means scrubbing through footage or guessing keywords. Plain keyword search fails when the learner's wording differs from the instructor's, and a general-purpose chatbot may answer fluently with material the course never covered.

### 1.2 Problem statement

Build a question-answering application that:

- accepts natural-language questions about course content;
- retrieves semantically relevant transcript passages;
- grounds generated answers in those passages only;
- recognises when the course does not contain the answer; and
- tells the learner exactly which video and timestamp each answer came from.

### 1.3 Objectives

1. Convert course videos into searchable, timestamped text.
2. Embed transcript chunks and store them in a persistent vector database.
3. Build a retrieval and generation pipeline for grounded answers.
4. Improve retrieved context through expansion, de-duplication, overlap removal and filtering.
5. Check that the context is sufficient before generating an answer.
6. Provide a web interface that shows answers with source references.
7. Evaluate retrieval quantitatively on a manually annotated dataset.

### 1.4 Scope

The system is a single-course, single-language, local-inference prototype. It has no user accounts, chat memory or streaming. Evaluation covers **retrieval**; generated-answer quality has not been formally evaluated (see Section 8.5).

---

## 2. System Architecture

The application has two parts: an **offline** stage that builds the knowledge base, and an **online** stage that answers questions.

```mermaid
flowchart LR
    subgraph Offline["Offline: knowledge-base preparation"]
        V[Course videos] --> FF[FFmpeg<br/>audio extraction]
        FF --> W[Whisper large-v2<br/>timestamped transcript]
        W --> CH[Chunks + metadata]
        CH --> EM[BGE-M3 embeddings]
        EM --> DB[(ChromaDB<br/>sigma_web_development)]
    end

    subgraph Online["Online: question answering"]
        L[Learner] --> FE[React frontend]
        FE -- "POST /ask" --> API[FastAPI backend]
        API --> RAG[RAG chain]
        RAG <--> DB
        RAG <--> OL[Ollama<br/>Llama 3.2]
        RAG --> API
        API --> FE
    end
```

### 2.1 Technology stack

| Component      | Technology                     | Role                                                        |
| -------------- | ------------------------------ | ----------------------------------------------------------- |
| UI             | React 19, Vite, Tailwind CSS 4 | Question form, answer and source display                    |
| HTTP client    | Axios                          | Frontend-to-backend calls                                   |
| API            | FastAPI, Uvicorn, Pydantic     | `/ask` endpoint, request validation, CORS                   |
| Orchestration  | LangChain                      | Prompts, document chain, Ollama and Chroma integrations     |
| Model runtime  | Ollama                         | Serves the embedding and language models locally            |
| Embeddings     | BGE-M3                         | 1024-dimensional vectors for chunks and questions           |
| Vector store   | ChromaDB                       | Persistent storage of text, metadata and vectors            |
| Language model | Llama 3.2 (temperature 0)      | Context filtering, sufficiency judgement, answer generation |
| Transcription  | Whisper `large-v2`             | Speech to timestamped English text                          |
| Media          | FFmpeg                         | Audio extraction from video                                 |

### 2.2 Design principles

- **Grounding first.** The prompt forbids filling gaps from pretrained knowledge, and a separate check can block generation entirely.
- **Deterministic where precision matters.** Timestamps are produced by code, not generated by the model.
- **Local and private.** No external APIs; everything runs through Ollama.
- **Explainable.** Every answer carries its source chunks.

---

## 3. Knowledge-Base Preparation

### 3.1 Source material

| Video | Title                                            | Chunks    | Length           |
| ----- | ------------------------------------------------ | --------- | ---------------- |
| 33    | Exercise 4 - Multi Color Website                 | 60        | 2.5 min          |
| 41    | Exercise 6 - Navbar using Flexbox                | 73        | 3.1 min          |
| 55    | JavaScript Variables, Data Types & Objects       | 733       | 20.0 min         |
| 57    | JavaScript Loops                                 | 533       | 16.0 min         |
| 65    | JavaScript Exercise 11 - Calculate the Factorial | 65        | 3.4 min          |
| 70    | JavaScript Exercise 12 - Color the Boxes         | 60        | 3.9 min          |
| 100   | Exercise 17 - Design This Layout                 | 54        | 2.9 min          |
| 107   | Hooks & State in React                           | 345       | 11.3 min         |
|       | **Total**                                        | **1,923** | **about 63 min** |

### 3.2 Audio extraction

FFmpeg strips the video stream and saves MP3 audio (`-vn -acodec libmp3lame`). Output files are named `<number>_<title>.mp3`; the later transcription step relies on this naming to recover the video number and title.

### 3.3 Transcription

Whisper `large-v2` transcribes each file with `language="hi"` and `task="translate"`, which means the course's **Hindi speech is translated to English** during transcription. Segment-level timestamps are kept; word-level timestamps are not. Consequently:

- transcript wording is Whisper's translation, not the instructor's literal words;
- technical terms may be mistranscribed (for example, a library name rendered phonetically);
- retrieval and answer quality are bounded by transcript quality.

### 3.4 Chunking

Each Whisper segment becomes one chunk. Segments average roughly two seconds of speech, which is why a single sentence is often split across several chunks. This makes timestamps precise but is also the reason context expansion (Section 4.3) is needed.

Each chunk carries:

| Field      | Description                                            |
| ---------- | ------------------------------------------------------ |
| `number`   | Course video number                                    |
| `title`    | Video title                                            |
| `start`    | Chunk start time, in seconds                           |
| `end`      | Chunk end time, in seconds                             |
| `chunk_id` | Sequential ID (`"0"` to `"1922"`) assigned when stored |

### 3.5 Embedding and storage

BGE-M3 (via Ollama) embeds each chunk into a 1024-dimensional vector. The same model embeds the learner's question so that both live in one vector space. Chunks, vectors and metadata are stored in a persistent ChromaDB collection named `sigma_web_development`, so the backend can reload the index without recomputing embeddings.

---

## 4. The RAG Pipeline

`ask_question()` in `rag_chain_06.py` coordinates the full flow.

```mermaid
flowchart TD
    A[Question] --> B{"Matches when/where<br/>pattern?"}
    B -- yes --> C[Keyword search]
    C --> D{Any match?}
    D -- yes --> Z1[Deterministic answer + sources]
    D -- no --> E
    B -- no --> E[Semantic retrieval, k = 10]
    E --> F[Context expansion, ±10 s]
    F --> G[Remove duplicates]
    G --> H[Remove repeated sentences]
    H --> I[LLM relevance filtering]
    I --> J{Any chunks left?}
    J -- no --> Z2[Fallback, no sources]
    J -- yes --> K[Sort chronologically, add mm:ss times]
    K --> L{Context sufficient?}
    L -- "evaluator error" --> Z3["Unable to verify context, no sources"]
    L -- no --> Z4[Fallback, no sources]
    L -- yes --> M[Llama 3.2 generates answer]
    M --> R{Answer is a refusal?}
    R -- yes --> Z6[Refusal, no sources]
    R -- no --> Z5[Answer + sources]
```

### 4.1 Navigation path (deterministic)

Questions matching a regular expression for _when, where, timestamp, what time, earliest, introduc\*, which video, first time, first mention, first taught_ are tried against keyword search first, because a small LLM tends to choose wrong timestamps or drop chunks.

1. Tokenise the question and drop stop-words, including words that describe the question rather than the topic (_timestamp, instructor, introduce, course, video_, and similar).
2. For each remaining term, count how many chunks contain it. Terms of 5+ characters match as prefixes (`tailwind` also matches `tailwindcss`); shorter terms must be whole words (`let` does not match `letter`).
3. Choose the **rarest** term that appears at least once, as it is likely the topic. In "At what timestamp does the instructor introduce Tailwind CSS?", `tailwind` beats `css`.
4. Sort every matching chunk by video number, then start time.
5. Build the answer in Python: the earliest mention with its video, title and time range; up to three further mentions; a per-video mention count; and a caveat that "earliest" applies only to the videos provided.

If no term matches, the question falls through to the normal pipeline.

### 4.2 Semantic retrieval

The question is embedded and ChromaDB returns the 10 nearest chunks (`k = 10`).

### 4.3 Context expansion

Chunks last about two seconds, so a hit rarely holds a full explanation. For every hit, all chunks from the same video that overlap the interval `[start - 10 s, end + 10 s]` are added. Ten hits typically expand to 58–101 chunks in the evaluation. Expanded chunks are de-duplicated by `(title, start, end)` and sorted by video number and start time.

### 4.4 Duplicate removal

Chunks with identical text are removed, so the same words are not sent to the model twice.

### 4.5 Overlap removal

Each chunk is split into sentences; any sentence already seen (case-insensitive exact match) in an earlier chunk is dropped, and chunks left with no sentences are removed. Note that this is exact-sentence matching, not fuzzy overlap detection. On the evaluation questions, this stage did not change the number of documents (Section 6.5), though it may have trimmed sentences inside them.

### 4.6 Contextual compression (LLM relevance filtering)

Remaining chunks are sent to Llama 3.2 in batches of 10 with the question. The model replies `RELEVANT: 1, 3, 5` (or `RELEVANT: NONE`), and only the chosen chunks are kept. This is **selection of whole chunks**, not extractive summarisation. If a reply cannot be parsed, the whole batch is kept, so a formatting error never silently discards evidence.

### 4.7 Context-sufficiency evaluation

Surviving chunks are sorted chronologically, given `mm:ss` timestamps and formatted with one template (video number, title, time range, transcript), used identically by the evaluator and the generator. The evaluator, Llama 3.2 with schema-constrained structured output, returns:

```json
{ "sufficient": true, "reason": "short explanation" }
```

Its rules say to judge using only the retrieved text, not to demand exact wording, to accept evidence combined across chunks, and to mark context insufficient only when it genuinely lacks the information.

| Outcome                     | System behaviour                                                           |
| --------------------------- | -------------------------------------------------------------------------- |
| No chunks survive filtering | Fallback message, empty sources                                            |
| Evaluator raises an error   | "Unable to verify the retrieved context. Please try again.", empty sources |
| `sufficient = false`        | Fallback message, empty sources                                            |
| `sufficient = true`         | Proceed to generation                                                      |

### 4.8 Answer generation

Llama 3.2 (temperature 0) acts as "Simmi", the teaching assistant. Its system prompt instructs it to:

- answer **only** from the provided context and never fill gaps from pretrained knowledge;
- explain concepts in simple language;
- answer _where_ questions with video number and title;
- answer _when_ questions with video number, title and the timestamp shown in the context, never inventing timestamps; and
- say the information is unavailable if the context is insufficient.

Metadata is included in the prompt through a custom document template. Without it, the document chain would pass only transcript text and the model could not cite videos or times.

### 4.9 Source construction

Each source object contains `video_title`, `video_number`, `start_time`, `end_time` (formatted `mm:ss`) and `content`. For the navigation path, the first five matches are returned as sources.

Sources are returned only when the system actually answers. They are an empty list when no chunks survive filtering, when the sufficiency judge says `false`, when the evaluator fails, and when the generated answer is itself a refusal. The refusal check (`is_not_available_answer()`) matches the standard "not available in the (provided) course material" wording. This is a heuristic: a refusal phrased differently would still show sources. The frontend needs no change because it renders the Sources block only when the list is non-empty.

---

## 5. Implementation

### 5.1 Backend modules

The numeric suffixes show the order in which the system is built.

| Module                    | Responsibility                                          |
| ------------------------- | ------------------------------------------------------- |
| `config.py`               | Paths, collection name, model names                     |
| `preprocessing_01.py`     | FFmpeg audio extraction; Whisper transcription to JSON  |
| `document_loader_02.py`   | Reads transcript JSON into LangChain `Document`s        |
| `embeddings_03.py`        | BGE-M3 embedding helpers (documents and queries)        |
| `vectorstore_04.py`       | Creates and loads the ChromaDB collection               |
| `retriever_05.py`         | Semantic retrieval, neighbour expansion, keyword search |
| `rag_chain_06.py`         | Orchestration, prompts, formatting, navigation path     |
| `context_checker_07.py`   | Structured sufficiency evaluator                        |
| `context_optimizer_08.py` | Duplicate removal, overlap removal, LLM filtering       |
| `main.py`                 | FastAPI application and endpoints                       |

### 5.2 API

| Endpoint    | Description                                                          |
| ----------- | -------------------------------------------------------------------- |
| `GET /`     | Health check: `{"message": "RAG Teaching Assistant API is running"}` |
| `POST /ask` | Body `{"question": "..."}`; returns `question`, `answer`, `sources`  |

Whitespace-only questions return HTTP 400; unexpected errors return HTTP 500 with the exception text. CORS allows only `http://localhost:5173`. The internal `reason` produced by the evaluator is logged server-side but not included in the API response.

### 5.3 Frontend

A single-page React app (`App.jsx`) with a question textarea, a submit button with a "Thinking..." loading state, an answer card, and a source list showing `Video N · start – end`, the title and the italicised excerpt. Axios posts to `${VITE_API_URL}/ask`, so `frontend/.env` must define `VITE_API_URL` (for example `http://127.0.0.1:8000`). Backend error details are shown in place of the answer when a request fails.

### 5.4 Design decisions and trade-offs

| Decision                                     | Reason                              | Trade-off                                            |
| -------------------------------------------- | ----------------------------------- | ---------------------------------------------------- |
| Segment-sized chunks                         | Precise timestamps                  | Context fragments; needs expansion                   |
| ±10 s expansion                              | Restores surrounding explanation    | Inflates context to 58–101 chunks before filtering   |
| LLM chunk filtering                          | Cuts irrelevant context cheaply     | Extra LLM calls; filter quality depends on the model |
| Separate sufficiency judge                   | Blocks answers with no evidence     | Another fallible model call                          |
| Deterministic navigation                     | Reliable video and time references  | Regex trigger and keyword choice are heuristic       |
| Same prompt template for judge and generator | They reason over identical evidence | None significant                                     |
| Local models                                 | Private, free, offline              | Slower and weaker than hosted models                 |

---

## 6. Retrieval Evaluation

### 6.1 Dataset

`backend/evaluation_dataset.json` holds 12 questions with an expected answer and annotated source intervals (video number plus start and end seconds).

| Category                                                         | Questions                             | Used for                             |
| ---------------------------------------------------------------- | ------------------------------------- | ------------------------------------ |
| Conceptual, factual, comparison, procedural, `course_navigation` | 10 (Q01–Q06, Q08–Q11)                 | Semantic retrieval metrics           |
| `navigation`                                                     | 1 (Q07)                               | Keyword-search evaluation            |
| `out_of_context`                                                 | 1 (Q12, "Explain quantum computing.") | Fallback behaviour, checked manually |

Q06 is labelled `course_navigation` in the dataset but is evaluated as a semantic question, since it asks what a specific video is about rather than where a topic is introduced. Only Q07 exercises the keyword-search path.

### 6.2 Relevance definition

A retrieved chunk is **relevant** if it is in the same video and its time span overlaps an annotated interval. The **ground truth** for a question is every chunk overlapping its annotated intervals. Because chunks last about two seconds, one short interval can correspond to several ground-truth chunks.

### 6.3 Metrics

```text
Precision@K   = relevant chunks in top K / K
Recall@K      = relevant chunks retrieved / ground-truth relevant chunks
MRR@K         = mean over questions of 1 / (rank of first relevant chunk)   [0 if none in top K]
Hit Rate@K    = questions with at least one relevant chunk / questions evaluated
```

For the optimized pipeline the final set has variable size, so **precision = relevant chunks in final set / size of final set**, and recall and hit rate are computed on that set. MRR is still calculated on the raw similarity-ranked top 5.

### 6.4 Baseline results (similarity search, k = 5)

| Metric      | Result |
| ----------- | ------ |
| Precision@5 | 0.2200 |
| Recall@5    | 0.1879 |
| MRR@5       | 0.4000 |
| Hit Rate@5  | 0.5000 |

Raw top-5 search found a relevant chunk for 5 of 10 questions (Q01, Q04, Q05, Q08, Q11), which matches the per-question reciprocal ranks recorded in the optimized run.

### 6.5 Optimized pipeline results

Configuration: `k = 10`, window 10 s, compression batch size 10.

| Metric                         | Result |
| ------------------------------ | ------ |
| Mean final-context precision   | 0.0962 |
| Mean final-context recall      | 0.3788 |
| MRR@5 (raw similarity ranking) | 0.4000 |
| Final-context hit rate         | 0.8000 |
| Mean context reduction         | 75.99% |

**Average chunks per question at each stage**

| Stage                         | Chunks |
| ----------------------------- | ------ |
| After retrieval and expansion | 78.1   |
| After duplicate removal       | 75.9   |
| After overlap removal         | 75.9   |
| After LLM filtering           | 19.1   |

Duplicate removal drops about two chunks per question, overlap removal removed no whole chunks in any of the 10 questions, and nearly all of the reduction comes from LLM filtering.

**Per-question results**

| ID  | Question (abridged)                    | Ground-truth chunks | Expanded | Final | Relevant kept | Precision | Recall | Raw RR@5 |
| --- | -------------------------------------- | ------------------- | -------- | ----- | ------------- | --------- | ------ | -------- |
| Q01 | What are JavaScript variables?         | 3                   | 84       | 23    | 1             | 0.043     | 0.333  | 1.00     |
| Q02 | Keywords for declaring variables       | 4                   | 91       | 26    | 2             | 0.077     | 0.500  | 0.00     |
| Q03 | `var` vs `let` scope                   | 8                   | 101      | 19    | 0             | 0.000     | 0.000  | 0.00     |
| Q04 | Why are loops used?                    | 6                   | 75       | 27    | 5             | 0.185     | 0.833  | 1.00     |
| Q05 | How many loop types?                   | 2                   | 81       | 20    | 1             | 0.050     | 0.500  | 1.00     |
| Q06 | Factorial exercise in video 65         | 6                   | 64       | 10    | 0             | 0.000     | 0.000  | 0.00     |
| Q08 | What to build in Exercise 17           | 11                  | 68       | 11    | 3             | 0.273     | 0.273  | 0.50     |
| Q09 | What are React Hooks?                  | 2                   | 58       | 15    | 1             | 0.067     | 0.500  | 0.00     |
| Q10 | What does `useState` provide?          | 3                   | 98       | 30    | 2             | 0.067     | 0.667  | 0.00     |
| Q11 | Purpose of Flexbox exercise (video 41) | 11                  | 61       | 10    | 2             | 0.200     | 0.182  | 0.50     |

### 6.6 Analysis

**Expansion recovers misses.** Q02, Q09 and Q10 had no relevant chunk in the raw top 5, yet all three contain relevant chunks in the final context. This is the main driver of the hit rate rising from 0.50 to 0.80. The two evaluations use different candidate sets (top 5 versus top 10 plus neighbours), so the comparison is indicative rather than like-for-like.

**Precision is structurally low.** Annotated intervals are only a few seconds long, while the final context holds about 19 chunks. Even a perfect hit leaves most chunks "irrelevant" by this definition, although many are neighbouring explanation that a human would consider useful. Precision here understates practical quality.

**Compression is the main cost-saver and the main risk.** It removes roughly three quarters of the context, but it is a small-LLM judgement. Q03 (8 ground-truth chunks) and Q06 (6) end with no relevant chunk at all.

**Questions naming a video are not exploited.** Q06 and Q11 mention "video 65" and "video 41", but retrieval is not restricted to those videos. Q06 fails completely despite naming its target video, which suggests that detecting video references and filtering by metadata is a high-value improvement.

### 6.7 Navigation evaluation

The single navigation question (Q07, Tailwind CSS card exercise) extracted the keyword `card`, found 1 matching chunk, and that chunk was the annotated one: keyword hit rate 1.0, earliest-source accuracy 1.0. One question shows that the mechanism works but says nothing about its general accuracy.

### 6.8 Interpretation guidance

- Do not compare baseline Precision@5 with optimized precision; the denominators differ.
- Optimized MRR equals baseline MRR by construction (same raw ranking).
- With 10 questions, one question shifts a metric by 10 percentage points.
- These are experimental results on a small manually annotated set, not performance guarantees.

### 6.9 Evaluation files

| File                                             | Purpose                                                   |
| ------------------------------------------------ | --------------------------------------------------------- |
| `backend/evaluation_dataset.json`                | Questions, expected answers, annotated intervals          |
| `backend/tests/evaluate_retrieval.py`            | Baseline and keyword evaluation                           |
| `backend/tests/evaluate_optimized_retrieval.py`  | Full-pipeline evaluation                                  |
| `backend/tests/validate_evaluation_dataset.py`   | Prints transcript text under each annotation for checking |
| `backend/tests/optimized_retrieval_results.json` | Per-question optimized results (matches Section 6.5)      |
| `backend/tests/retrieval_results.json`           | Baseline output; see note below                           |

> **Reproducibility note.** The committed `retrieval_results.json` uses older field names (`precision`, `source_recall`) and aggregates to different values than Section 6.4. It appears to come from an earlier version of the baseline script or dataset. Re-run `evaluate_retrieval.py` to regenerate it. The baseline figures in this report are consistent with the MRR and hit counts in `optimized_retrieval_results.json` but should be confirmed by that re-run.

---

## 7. Testing and Validation

### 7.1 Automated and build checks

| Check          | Command                        | Result                                                                        |
| -------------- | ------------------------------ | ----------------------------------------------------------------------------- |
| Python syntax  | `python -m compileall backend` | Passed, with no syntax errors                                                 |
| Frontend build | `npm run build` (Vite 8.4.1)   | Passed: 80 modules; CSS 13.87 kB (3.58 kB gzip); JS 286.12 kB (92.50 kB gzip) |

Compilation verifies syntax only, not runtime behaviour or installed dependencies.

### 7.2 Manual checks

| Scenario                                      | Outcome                                                                                                                                                                           |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Frontend-to-backend round trip                | Demonstrated                                                                                                                                                                      |
| Out-of-context question ("quantum computing") | Fallback message returned, but **unrelated sources were also displayed**. Fixed afterwards by returning empty sources on fallback (Section 4.9); this re-test is still to be done |
| Conceptual question (`let` vs `const`)        | Broadly relevant answer, with some irrelevant sources                                                                                                                             |
| Evaluator consistency                         | One run returned `sufficient = true` while its reason said the topic was not covered                                                                                              |

### 7.3 Summary

| Area                                  | Status                                                         |
| ------------------------------------- | -------------------------------------------------------------- |
| Python syntax compilation             | Passed                                                         |
| Frontend production build             | Passed                                                         |
| End-to-end interaction                | Demonstrated manually                                          |
| Out-of-context fallback               | Works; sources now suppressed in code (manual re-test pending) |
| Judge consistency                     | Needs validation                                               |
| Automated end-to-end regression suite | Not available                                                  |

The `test_*.py` files in `backend/tests/` are manual smoke scripts that print results; they contain no assertions and are not a regression suite.

---

## 8. Limitations and Known Issues

### 8.1 Unreliable sufficiency judge

The judge is a small local model producing a structured decision. A contradictory output (`sufficient = true` with a reason saying the information is absent) was observed, so schema-valid output does not guarantee logical consistency. In that case the generator's own instruction to say "not available" is the safeguard, and the post-generation refusal check then hides the sources. That check relies on the standard refusal wording, so it is not a complete fix.

### 8.2 Irrelevant sources beside fallback answers (fixed)

In the version that was manually tested, a `sufficient = false` result returned the fallback message together with the retrieved passages, which could be unrelated to the question. The answer said "not available" while the source list suggested otherwise. The backend now returns an empty source list for fallback, "unable to verify" and detected-refusal responses (Section 4.9). Remaining gap: a refusal worded differently from the standard message is not detected. Re-test the quantum-computing question to confirm the fix.

### 8.3 Retrieval relevance

Expansion helps continuity but also adds off-topic neighbours, and the LLM filter can discard the right chunks (Q03, Q06). Retrieval ignores explicit video references in the question.

### 8.4 Heuristic navigation path

- The trigger regular expression is broad: words such as _when_ and _where_ can match questions that are not about course location, for example "When should I use `const`?".
- The rarest-term heuristic can pick the wrong topic word when a question contains an uncommon but unimportant word.
- "Earliest" is computed over the 8 included videos and assumes video number reflects course order.

### 8.5 Evaluation scope

The dataset has 12 questions. Only retrieval is measured; answer correctness, completeness and faithfulness to context are not evaluated. Evaluation does not run the sufficiency judge or generator.

### 8.6 Transcript quality

Transcripts come from Whisper's Hindi-to-English translation. Errors in transcription or translation flow into retrieval and answers, and no transcript quality measurement was done.

### 8.7 Operational constraints

- Requires Ollama, both models and a locally built vector store; the vector store is git-ignored and must be created before first use.
- Each normal question triggers several sequential LLM calls (filtering batches, judging, answering), so latency can be noticeable on modest hardware.
- The vector store handle is re-created per request.
- Dependencies in `requirements.txt` are unpinned, and CORS allows only one origin.

---

## 9. Future Work

Items are ordered roughly by expected value for effort. These are proposals, not implemented features.

1. **Structured refusals.** Replace the string-matching refusal check with a structured model output (for example `{answer, can_answer}`) so that source hiding does not depend on wording.
2. **Validate the judge.** Reject or retry results where `sufficient` and `reason` disagree; optionally add a rule-based pre-check on retrieval scores.
3. **Metadata-aware retrieval.** Detect "video N" in the question and filter or boost that video.
4. **Tighten the navigation path.** Require stronger _where/when_ patterns, and expand the navigation evaluation beyond one question.
5. **Merge chunks before embedding.** Test windows of several segments to reduce reliance on expansion.
6. **Compare retrieval settings** (`k`, window size, batch size, filtering on or off) using the existing annotated dataset.
7. **Evaluate answers.** Add faithfulness, correctness and refusal-accuracy evaluation, including a larger out-of-context set.
8. **Expand the dataset** across more topics and question types, with a second annotator to check relevance labels.
9. **Reproducibility.** Pin dependency versions, provide a one-command data and vector-store setup, add `frontend/.env.example`, and convert smoke scripts into assertion-based tests.
10. **Product features.** Conversation memory, streaming responses, and links that jump to the cited moment in the video.

---

## 10. Conclusion

The project delivers an end-to-end teaching assistant that combines timestamped transcription, BGE-M3 retrieval, context expansion and filtering, a sufficiency check, and grounded generation with source citations, all running locally. Deterministic handling of _when/where_ questions keeps video and timestamp references reliable.

Evaluation shows that context expansion lifts the share of questions with at least one relevant chunk from 50% to 80% and that the pipeline cuts context by 76% on average, while also revealing where the design is fragile: the small-model filter and judge sometimes discard or misjudge evidence, questions that name a video are not routed to it, and refusal detection after generation relies on wording. Because the evaluation set is small and measures retrieval only, the results are best read as a baseline and a map of what to improve next. The Section 9 priorities (structured refusals, judge validation, metadata-aware retrieval and a larger evaluation set) address those weaknesses directly.

---

## Appendices

### Appendix A: Commands

```bash
# Pull models
ollama pull bge-m3
ollama pull llama3.2

# Backend setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Build vector store (from project root)
python -m backend.src.vectorstore_04

# Frontend setup
echo "VITE_API_URL=http://127.0.0.1:8000" > frontend/.env
cd frontend && npm install && cd ..

# Run
python -m uvicorn backend.main:app --reload       # terminal 1
cd frontend && npm run dev                         # terminal 2

# Checks
python -m compileall backend
cd frontend && npm run build

# Evaluation (from project root)
python backend/tests/evaluate_retrieval.py
python backend/tests/evaluate_optimized_retrieval.py
```

URLs: frontend `http://localhost:5173`, API `http://127.0.0.1:8000`, docs `http://127.0.0.1:8000/docs`.

### Appendix B: Reporting the results accurately

When presenting these results in a resume, interview or talk:

- Give baseline metrics with their `@5` label.
- Call the optimized precision **mean final-context precision**, not Precision@5.
- Say that optimized MRR@5 is measured on the raw similarity ranking.
- Describe 75.99% as **mean context reduction**.
- Do not claim precision improved over baseline; the denominators differ.
- Say the navigation evaluation used a single question.
- Call everything experimental results on a small, manually annotated dataset.

### Appendix C: Glossary

| Term                   | Meaning                                                                                        |
| ---------------------- | ---------------------------------------------------------------------------------------------- |
| RAG                    | Retrieval-Augmented Generation: retrieve relevant documents, then generate an answer from them |
| Chunk                  | One timestamped transcript segment, the unit stored and retrieved                              |
| Embedding              | A numeric vector representing the meaning of text                                              |
| Context expansion      | Adding neighbouring chunks from the same video to a retrieved chunk                            |
| Contextual compression | Here, LLM selection of the chunks relevant to a question                                       |
| Sufficiency check      | A model call that decides whether the context can answer the question                          |
| Fallback message       | "This information is not available in the provided course material."                           |
