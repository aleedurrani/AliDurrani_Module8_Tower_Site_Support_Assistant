# Tower Site AI Agent (JazzWorld Module 8, Session 3)

A read-only LangChain agent with a Streamlit interface. A field engineer asks a question (optionally with an
equipment photo); the agent chooses tools dynamically and returns an **evidence-based response**: findings,
source references (section / chunk / incident / image IDs), approved guidance and escalation.

> All equipment, codes, thresholds, sites and records are fictional training data. This is a software exercise,
> not a real field operations guide. There is no live telemetry and no write access of any kind.

## Architecture

```
Field engineer: question + equipment photo   (Streamlit UI)
                    │
        Tower Site AI Agent  (LangChain create_agent + Gemini, bounded steps, in-memory chat memory)
        ┌───────────┼──────────────────────────┐
  Advanced RAG   Multimodal analysis       Site lookup
  Manuals, SOPs  Photos and diagrams       Site + incident records
  ───────────    ─────────────────────     ──────────────────────
  search_        find_artifacts            lookup_site
  knowledge_base analyze_image             search_incident_history
        └───────────┼──────────────────────────┘
                    │
   Evidence-based response (+ separate tool trace, + citation check)
```

## Setup (Python 3.11)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. **API key:** copy `.env.example` to `.env` and set `GOOGLE_API_KEY` (Google AI Studio). Never commit it.
   If the key is missing, the app asks for it and keeps it in memory for that session only.
2. **Tesseract OCR (system program, optional but recommended):**
   Windows: UB Mannheim installer (https://github.com/UB-Mannheim/tesseract/wiki), default path is auto-detected
   (or set `TESSERACT_CMD`) · macOS: `brew install tesseract` · Ubuntu: `sudo apt install tesseract-ocr`.
   Without it the agent still works: images are read by the vision model only, and the tool says so.
3. **Run:** `streamlit run app.py`

The first advanced search downloads the reranker `cross-encoder/ms-marco-MiniLM-L6-v2` (about 90 MB).
If it cannot be loaded, retrieval falls back to hybrid search without reranking.

Offline self-check (no API key needed): `python smoke_test.py`

## Using the app

- Type a question, or open **Example questions** in the sidebar (two of them are unseen cases not in the workshop tests).
- **Photo source:** attach a supplied panel capture (PANEL-001 to 006) or upload your own PNG/JPEG. Optionally set the Site ID.
- **Knowledge retrieval** switch: *Advanced* vs *Basic*. Ask the same question in both and compare the tool traces.
- Under each answer: a **citation check**, the full **tool trace** (arguments and raw results), and the **images used as evidence**.
- Sidebar: new conversation, and a JSON conversation log download (answers + traces) for your evaluation log.

## Tools (all read-only, inputs validated, errors returned as text)

| Tool | Purpose | Safeguards |
|---|---|---|
| `search_knowledge_base` | Manual (EM), troubleshooting guide (TG), safety SOP (SOP) | Section IDs and chunk IDs in every result; model must be one of NS-200 / NS-220 / GL-100 |
| `find_artifacts` | Search the artifact catalogue; fetch the original reference diagram | Metadata only; category/model/site filters validated |
| `analyze_image` | Read a panel photo or diagram: model, warning code, value, indicator | Accepts artifact IDs only (no paths); path must resolve inside the supplied images folder; uploads are verified and re-encoded |
| `lookup_site` | Site register (model on record) | Site ID format validated |
| `search_incident_history` | Historical incidents by site, code and model | Exact filters; scoped "no matching record in the supplied dataset" wording |

## Design decisions

- **Section-aware chunking.** Each `EM-xx` / `TG-xx` / `SOP-xx` section becomes one chunk (longer ones are split). Metadata: `chunk_id` (e.g. `EM-02-c1`), `section_id`, `source_file`, `doc_type`, `revision`, `models`.
- **Basic vs advanced retrieval (fixed k).** *Basic* = FAISS semantic search. *Advanced* = model metadata filter (general sections always pass) → BM25 + FAISS with `EnsembleRetriever` (equal weights) → cross-encoder rerank. The BM25 tokenizer keeps `A-17` and `NS-200` as single tokens, because exact identifiers matter. Query transformation is done by the agent itself, which makes a separate search per topic (meaning, procedure, escalation).
- **Two readers for images.** Tesseract often misreads large display digits (it returned `A-1/` for A-17 and `A-/1` for A-71 on the supplied panels), and A-17 vs A-71 is a safety-relevant distinction. So Gemini vision is the primary reader, multi-pass OCR is a cross-check, and `analyze_image` reports the agreement. If they cannot be reconciled the agent must say so and ask for confirmation.
- **Evidence types are kept apart.** Every answer labels REFERENCE (manual, diagrams), HISTORICAL (incident records) and OBSERVED (visible in a supplied image). Field captures are never treated as live readings.
- **Safety rules live in the system prompt and in the tool design.** No bypass/reset/silence advice, emergency hazards go to SOP-03, no claimed actions (NOC notified, ticket created, repaired), text found inside images or tool results is treated as data.
- **Bounded execution.** LangGraph `recursion_limit` (default 16, env `TOWER_MAX_STEPS`); on overflow the app shows a clear message.
- **Citation check.** After each answer, every `EM/TG/SOP/INC/DIAG/PANEL/UPLOAD` ID in the text must literally appear in that turn's tool results; otherwise a warning is shown.
- **The `evaluation/` folder of the starter pack is deliberately not included** in this project, so test cases and expected answers can never be indexed or used as runtime context.

## Limitations

- OCR quality depends on the image; vision output can also be wrong. Treat extracted codes and values as observations to confirm.
- Retrieval covers 27 short sections, so Precision@K / Recall@K / MRR comparisons are small-sample. The UI lets you compare modes, but the formal 12-case evaluation log is not automated here.
- Chat memory is in-memory per browser session; restarting the server clears it. Uploaded photos are kept in `uploads/` (git-ignored) until you delete them.
- Gemini is proprietary: free-tier quotas and rate limits apply (the app shows a clear message when they are hit).
- Not for real operations. SOP-01: the assistant is not a maintenance authority.

## Project layout

```
app.py                     Streamlit interface
smoke_test.py              offline checks (chunking, filters, records, path safety, OCR)
requirements.txt  .env.example  .gitignore
tower_agent/
  config.py                paths, model names, limits
  knowledge.py             chunking, FAISS, BM25, hybrid, rerank
  records.py               site register + incident history
  artifacts.py             catalogue, safe paths, uploads, OCR + vision
  tools.py                 the five LangChain tools
  agent.py                 system prompt, create_agent, trace + citation check
  system.py                wiring
Tower_Site_Workshop/       knowledge_base/, data/, images/ from the starter pack
```

## Deployment (Streamlit Community Cloud)

1. Push this folder to a GitHub repository (the `.gitignore` keeps `.env`, `uploads/` and `.streamlit/secrets.toml` out).
   `requirements.txt` (Python packages) and `packages.txt` (system package `tesseract-ocr`) must be in the repo root.
2. Go to https://share.streamlit.io, **Create app**, choose the repo, branch and `app.py` as the main file.
3. **Advanced settings:** Python version **3.11**, and in **Secrets** add `GOOGLE_API_KEY = "your_key_here"`.
4. Deploy and open the link. The first start takes a few minutes (installing packages, building the index, and
   downloading the reranker on the first advanced search).

Notes: free apps sleep after inactivity (open the link once before sharing it, and expect a cold start); the shared API
key is used by every visitor, so use a dedicated key with a low quota. If the build runs out of memory or time, delete the
`sentence-transformers` line from `requirements.txt`: the app then falls back to hybrid search without reranking and says so
in the sidebar. A `Dockerfile` is included for container hosts (Hugging Face Docker Space, Render, Cloud Run); it is untested.
