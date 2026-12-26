# VideoNotes — YouTube Research Assistant

A campus portfolio project for exploring long educational videos through timestamped transcript search and retrieval-augmented generation (RAG).

## Problem

Watching an entire lecture again to find one definition takes time. VideoNotes indexes transcripts from one or more videos, retrieves relevant evidence, and produces a cited answer. It also links to the corresponding YouTube timestamp when a real video ID was supplied.

## Features

- Import SRT, WebVTT or timestamped text files; optionally fetch available YouTube captions.
- Search multiple transcripts using local TF-IDF sparse vectors and cosine similarity.
- Offline evidence mode works without a paid AI API; optional OpenAI generation receives only retrieved passages.
- Inspect source passages, similarity scores and timestamp links.
- Abstain when evidence is missing; reject invalid generated citation IDs.
- Two original practice lessons, nine unit tests and a small retrieval benchmark.

## Run locally

Python 3.10+ is recommended.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Choose **Load sample lessons**, then ask:
- What is supplier OTIF?
- How is shipping cost per shipment calculated?
- What is prompt injection?

For your own video, paste its URL and use **Fetch YouTube captions** if the captions are accessible. If that fails, export captions you have permission to use and upload an SRT, VTT or timestamped text file. A plain text caption looks like `01:30 | This is the caption.`

Optional generation: select OpenAI generation, provide your own API key or set OPENAI_API_KEY in your local environment, and select a model available to your account. API usage may incur fees. Never commit credentials. Transcript snippets and questions are sent to the API only in generation mode.

## Architecture

```
Caption input -> normalize timestamps -> overlapping chunks
                                          |
Question -> TF-IDF vector -> cosine retrieval -> top-k passages
                                          |
                         offline quotes OR optional LLM
                                          |
                              cited answer + source links
```

## Evaluation

```bash
python -m unittest discover -v
python evaluate.py
```

Local core checks: 9/9 unit tests passed, 8/8 small deterministic retrieval cases passed (seven known-answer queries and one out-of-domain query). These are smoke tests on synthetic practice captions, not evidence of production accuracy. Live YouTube fetch, OpenAI generation, Streamlit runtime and Docker runtime require environment/network testing.

## Design decisions

- TF-IDF was chosen for a small corpus and transparent, dependency-free indexing. It does not capture synonyms as well as dense neural embeddings.
- Chunk overlap retains context, with a trade-off of duplicated evidence.
- Offline mode returns relevant transcript sentences rather than generating claims.
- Citation checks validate the ID format only; they do not guarantee each claim is supported. A future improvement would be an evidence-entailment evaluation and semantic embeddings.
- The app keeps its corpus in session memory; it is not a persistent multi-user service.

## Docker (optional)

```bash
docker build -t videonotes .
docker run --rm -p 8501:8501 videonotes
```

## Repository map

| File | Purpose |
| --- | --- |
| app.py | Streamlit interface |
| rag.py | Parsing, chunking, retrieval and answer generation |
| sample_*.txt | Original practice captions with no real video ID |
| test_rag.py | Automated unit tests |
| evaluate.py | Retrieval smoke benchmark |
| INTERVIEW_NOTES.md | Design walkthrough and learning exercises |

## Responsible use

Only index captions you have permission to use. Retrieved content is untrusted; model instructions treat it as evidence, but this mitigation does not eliminate prompt injection. No API keys or real user data are included. The project is a learning prototype; validate it and understand the implementation before demonstrating it in an interview.
