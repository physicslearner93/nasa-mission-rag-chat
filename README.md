# NASA Mission Intelligence: RAG Chat System

How well does a retrieval-augmented chat system answer questions about Apollo 11, Apollo 13 and Challenger from NASA's own transcripts, and where does it break?

## Key findings

- The collection holds 8,045 chunks from 12 NASA text files: Apollo 11 4,312, Apollo 13 3,182 and Challenger 551.
- Across 7 test questions (gpt-4.1-mini, k = 5), mean faithfulness was 0.931 and mean response relevancy 0.586. The model stayed inside the retrieved text; it just did not always get the right text.
- Two questions scored 0 on relevancy because retrieval returned countdown and summary chunks instead of the landing and launch-failure passages. The model said the excerpts did not contain the answer instead of filling in from memory, so faithfulness on both was 1.0.
- The Apollo 13 question retrieved a chunk about a helium tank burst disk instead of the oxygen tank failure, and the answer described the wrong event. Faithfulness of 0.583 was the metric that flagged it.
- Limits: 7 questions is a small test set. BLEU (0.036) and ROUGE (0.145) understate quality because the answers are paraphrased and longer than the references. The source texts and the vector store are not in this repo, so rebuilding needs the NASA data.

## What I did

- Built the embedding pipeline: 1,000-character chunks with 200 characters of overlap, `text-embedding-3-small`, ChromaDB with mission, source and category metadata, and skip, update and replace modes.
- Wrote retrieval with an optional mission filter, over-fetching, near-duplicate removal and numbered `[Source N]` context headers.
- Wrote the answer prompt to use only retrieved context, cite sources and say when the documents do not cover a question, keeping the last 6 turns.
- Built a RAGAS evaluator (relevancy, faithfulness, BLEU, ROUGE) where one failing metric does not break the others, a batch evaluation over 7 questions in 6 categories, a Streamlit chat with live scores, and 14 offline tests.
- Diagnosed each low score and listed fixes: hybrid keyword and vector search, query rewriting, re-ranking, smaller chunks for transcripts.

## Tools

Python, OpenAI API (`text-embedding-3-small`, `gpt-4.1-mini`), ChromaDB, RAGAS, LangChain, Streamlit, sacrebleu, rouge-score, pytest.

## Files

| File | What it is |
|---|---|
| `PROJECT_WRITEUP.md` | Project report: components, collection stats, results and analysis |
| `embedding_pipeline.py` | Chunking, embedding and ChromaDB loading |
| `rag_client.py` | Retrieval, filtering, de-duplication and context formatting |
| `llm_client.py`, `openai_settings.py` | Answer generation and API settings |
| `ragas_evaluator.py` | Per-answer evaluation metrics |
| `batch_evaluate.py`, `evaluation_dataset.txt` | Batch evaluation script and the 7-question test set |
| `results/` | Batch evaluation output (per question and aggregate) |
| `chat.py`, `chat_screenshot.png` | Streamlit chat app and screenshot |
| `tests/` | 14 offline tests |
| `requirements.txt` | Dependencies |
| `NOTICE.md` | Terms of use |
