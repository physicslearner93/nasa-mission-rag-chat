# NASA Mission Intelligence: RAG Chat System, Project Report

## What was built

| Component | File | What it does |
|---|---|---|
| Embedding pipeline | `embedding_pipeline.py` | Reads the 12 NASA text files, splits them into 1,000-character chunks with exactly 200 characters of overlap (preferring a sentence break), embeds them with `text-embedding-3-small`, and stores them in ChromaDB (cosine distance) with mission, source, category and chunk metadata. Supports `skip`, `update` and `replace` modes and prints collection statistics. |
| Retrieval | `rag_client.py` | Discovers ChromaDB collections, embeds the question, applies an optional mission filter, over-fetches 2k results, sorts by distance and removes near-duplicate chunks, then formats a numbered context with `[Source N] Mission / Category / file` headers. |
| Answer generation | `llm_client.py` | NASA-expert system prompt that answers only from the retrieved context, cites `[Source N]`, and says plainly when the documents do not cover the question. Keeps the last 6 conversation turns. Temperature 0.2. |
| Evaluation | `ragas_evaluator.py` | Validates inputs, then scores Response Relevancy and Faithfulness (LLM-based), plus BLEU and ROUGE when a reference answer exists and non-LLM context precision when reference contexts exist. A failing metric is reported in `metric_errors` without breaking the others. |
| Batch evaluation | `batch_evaluate.py`, `evaluation_dataset.txt` | Runs 7 test questions across emergency, crew, technical, timeline, disaster analysis and overview categories, and saves per-question and aggregate results to `results/`. |
| Chat app | `chat.py` | Streamlit chat with collection picker, model choice, number of documents, mission filter and live RAGAS scores. Screenshot: `chat_screenshot.png`. |
| Tests | `tests/test_offline.py` | 14 offline tests with fake embeddings (chunk size and overlap, IDs, update modes, filter, de-duplication, context format, error handling). All pass. |

## How to run

```bash
pip install -r requirements.txt
# put the course key in .env as OPENAI_API_KEY=...
python embedding_pipeline.py --data-path ./data_text --chunk-size 1000 --chunk-overlap 200
python embedding_pipeline.py --stats-only
python batch_evaluate.py --dataset evaluation_dataset.txt --k 5
streamlit run chat.py
python -m pytest -q tests
```

## Collection built

8,045 chunks: Apollo 11 4,312, Apollo 13 3,182, Challenger 551. By category: public affairs 3,110, technical 2,528, command module 431, mission audio 551, NASA archive 629, technical report 487, flight plan 309.

## Batch evaluation results (7 questions, k = 5, gpt-4.1-mini)

| # | Category | Relevancy | Faithfulness | BLEU | ROUGE |
|---|---|---|---|---|---|
| 1 | Emergency: what went wrong on Apollo 13 | 0.860 | 0.583 | 0.034 | 0.176 |
| 2 | Emergency: how the crew survived | 1.000 | 1.000 | 0.123 | 0.151 |
| 3 | Crew of Apollo 11 | 1.000 | 1.000 | 0.004 | 0.290 |
| 4 | Apollo 11 landing descent | 0.847 | 1.000 | 0.027 | 0.075 |
| 5 | Apollo 11 timeline | 0.000 | 1.000 | 0.015 | 0.190 |
| 6 | Challenger launch | 0.000 | 1.000 | 0.027 | 0.064 |
| 7 | Overview of all missions | 0.393 | 0.933 | 0.024 | 0.068 |
| | **Mean** | **0.586** | **0.931** | **0.036** | **0.145** |

## What the numbers show

- **Faithfulness is high (mean 0.93).** The model stays inside the retrieved text. On questions 5 and 6 it said the excerpts did not contain the answer instead of filling the gap from general knowledge. That is the behavior the system prompt asks for, and it is why faithfulness is 1.0 there.
- **Relevancy is the weak point (mean 0.59), and the main cause is retrieval.** Questions 5 and 6 score 0 because the retrieved chunks were countdown and summary text rather than the landing or launch-failure passages, so the honest answer was "not in the documents". Question 1 retrieved an Apollo 13 chunk about a helium tank burst disk instead of the oxygen tank failure, so the answer described the wrong event; its faithfulness of 0.58 flags that problem. Question 7 is broad and retrieval pulled mostly Apollo 11 flight plan chunks. Generation also contributes: in questions 5 and 6 the model says the excerpts lack the answer, which is honest, but a strict reader could take it as a claim about the whole archive, and in question 1 it presented the wrong event as the answer instead of flagging the mismatch. A stricter prompt rule ("if the context does not mention the event asked about, say so") would reduce this.
- **BLEU and ROUGE are low across the board.** The answers are paraphrased and longer than the short reference answers, so word-overlap metrics understate quality. They are useful as a trend check, not as a pass mark.

## Improvements that would raise relevancy

1. Hybrid search (keyword plus vector) so exact terms such as "oxygen tank", "1202" or "throttle up" pull the right transcript lines.
2. Query rewriting or multi-query retrieval for broad questions, and per-mission retrieval for the overview question so each mission is represented.
3. A re-ranking step over the top 20 candidates before passing 5 to the model.
4. Smaller chunks for the noisy transcript files, which mix many short radio calls in one chunk.

## Known limits

- Chunk IDs use mission, file name and chunk number, so two files with the same name in one mission folder would collide. The NASA corpus has unique file names.
- `rag_client.py` embeds questions with `text-embedding-3-small`; a collection built with a different embedding model must be queried with that same model.
