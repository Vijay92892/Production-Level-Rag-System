# Ask the docs

A chat app that answers questions from your documents and shows the page each answer came from.
If the documents don't contain the answer, it says so. A second AI model checks each answer, and the
result is shown next to it. Visitors can also upload their own PDF.

**How it works:** files are split into chunks and stored in Postgres with embeddings. Each question
runs a hybrid search (meaning + exact keywords), and a language model answers from the best five chunks.
A visitor's short PDF (up to `WHOLE_DOCUMENT_CHUNKS` chunks, default 15) is given to the model whole.

| File | Job |
|---|---|
| `streamlit_app.py` | Entry point: settings, code reloading, page menu |
| `app_pages/chat.py` | Chat page, with each answer's check beside it |
| `app_pages/evaluation.py` | Evaluation page: shows the latest saved test results |
| `app_pages/health.py` | Health page: live answers, speed, hand-overs and failures |
| `ingest.py` | Adds, updates and deletes documents |
| `rag/documents.py` | Reads, cleans and splits files |
| `rag/db.py` | Storage, hybrid search, daily question limit, saved events |
| `rag/pipeline.py` | Search, prompt, answer, sources |
| `rag/judge.py` | The AI judge: checks each claim and citation against the sources |
| `rag/metrics.py` | Search quality: hit rate, recall and MRR |
| `rag/events.py` | Event log lines, also saved for the Health page (no private text) |
| `rag/upload.py` | A visitor's own PDF, kept in memory for that visit only |
| `rag/config.py` | Settings |
| `evals/` | Question sets and test runner; results in `evals/results/latest.json` |
| `tests/` | Automated tests (free and offline) |

## Run it locally

You need [uv](https://docs.astral.sh/uv/), an NVIDIA API key, and a Postgres database with pgvector
(a free [Neon](https://neon.com) project works).

```
cd rag-app
uv sync --group dev
copy .env.example .env          (then fill in .env)
uv run ingest.py ../docs/langchain_demo.pdf
uv run streamlit run streamlit_app.py
```

## Check your changes

```
uv run --group dev pytest       code works (free, offline)
uv run python -m evals.run      answers are good (uses the API)
```

To refresh the Evaluation page, run the full report and commit the results file:

```
uv run python -m evals.run --models each --judge --save evals/results/latest.json
```

It answers 37 questions with every model and checks each answer with an AI judge
(`JUDGE_MODEL`, a different model from the ones tested). Expect it to take a while on the free API.

## Deploy for free on Streamlit Community Cloud

1. Push the code to GitHub.
2. On https://share.streamlit.io, create an app from the repository.
   Set the main file to `rag-app/streamlit_app.py`, and in advanced settings choose Python 3.12.
3. In the same advanced settings, add the secrets:

   ```toml
   DATABASE_URL = "postgresql://..."
   NVIDIA_API_KEY = "nvapi-..."
   ```

## Good to know

- Anyone who can open the app can read parts of every document added with `ingest.py`. Only add public ones.
- PDFs uploaded on the page are visible to that visitor only and are never saved, but their text is sent
  to the AI provider. Limits: 5 MB, 50 pages, 3 uploads per visit (see `rag/config.py`).
- Each question makes one extra API call to check the answer (`JUDGE_MODEL`, a comma-separated list tried in order). Refusals are not checked.
- `DAILY_QUESTION_LIMIT` caps total use across all visitors. The per-visit limit resets on page refresh.
- Chat models are tried in order. One that fails or says nothing for `MODEL_TIMEOUT` seconds (default 15)
  goes to the back of the line for 5 minutes, so visitors aren't kept waiting by a stuck model. It is
  only tried sooner if every other model fails too. Judge models work the same way (a reply that isn't
  valid JSON of the right shape counts as a failure),
  and the model that wrote an answer is never used to judge it. If a model breaks partway through an
  answer, the partial text is cleared and the next model writes the whole answer.
- If the embedding service fails, or a question's embedding takes over `EMBEDDING_TIMEOUT` seconds
  (default 5; uploads get `MODEL_TIMEOUT`), search uses keywords only for 5 minutes and the page says so. Question
  search and PDF uploads share this, so an outage costs at most one wait.
- Hosted models get retired. If answers stop working, update `CHAT_MODELS`; if checks stop working, update `JUDGE_MODEL`. If you change
  `EMBEDDING_MODEL`, re-embed everything with `uv run ingest.py --reset <files>`.
- After a push to `main`, the live app picks up new code by itself on the next page load.
- Free hosting sleeps when idle, so the first visit after a quiet period is slow.
