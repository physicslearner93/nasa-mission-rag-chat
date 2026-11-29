from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional

from openai_settings import EMBEDDING_MODEL, get_api_key, get_base_url

# RAGAS imports
try:
    from ragas import SingleTurnSample
    from ragas.metrics import BleuScore, NonLLMContextPrecisionWithReference, ResponseRelevancy, Faithfulness, RougeScore
    from ragas import evaluate
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

EVALUATOR_MODEL = "gpt-4.1-mini"


def _evaluator_models():
    """LLM and embeddings used by the LLM-based RAGAS metrics."""
    key = get_api_key()
    base_url = get_base_url(key)
    extra = {"base_url": base_url} if base_url else {}
    llm = LangchainLLMWrapper(ChatOpenAI(model=EVALUATOR_MODEL, api_key=key, temperature=0, **extra))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=key, **extra))
    return llm, embeddings


def validate_inputs(question, answer, contexts) -> Optional[str]:
    """Return an error message for empty or malformed inputs, or None when they are usable."""
    if not isinstance(question, str) or not question.strip():
        return "Question is empty or not text."
    if not isinstance(answer, str) or not answer.strip():
        return "Answer is empty or not text."
    if not isinstance(contexts, (list, tuple)) or not contexts:
        return "No retrieved context to evaluate against (contexts must be a non-empty list of strings)."
    if not all(isinstance(c, str) and c.strip() for c in contexts):
        return "Contexts must all be non-empty strings."
    return None


def evaluate_response_quality(question: str, answer: str, contexts: List[str],
                              reference: Optional[str] = None,
                              reference_contexts: Optional[List[str]] = None) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics

    Always computes Response Relevancy and Faithfulness. When a reference answer is given
    (batch evaluation), also computes BLEU and ROUGE; when reference contexts are given,
    also computes non-LLM context precision.
    Returns {metric_name: score}; on invalid input returns {"error": message} and never raises.
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}

    problem = validate_inputs(question, answer, contexts)
    if problem:
        return {"error": problem}

    try:
        evaluator_llm, evaluator_embeddings = _evaluator_models()
    except Exception as e:
        return {"error": f"Could not create evaluator models: {e}"}

    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=list(contexts),
        reference=reference,
        reference_contexts=list(reference_contexts) if reference_contexts else None,
    )

    builders = {
        "response_relevancy": lambda: ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        "faithfulness": lambda: Faithfulness(llm=evaluator_llm),
    }
    if reference:
        builders["bleu_score"] = BleuScore
        builders["rouge_score"] = RougeScore
    if reference_contexts:
        builders["context_precision"] = NonLLMContextPrecisionWithReference

    results: Dict[str, float] = {}
    failures = []
    metrics = {}
    for name, build in builders.items():
        try:
            metrics[name] = build()
        except Exception as e:
            failures.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
    for name, metric in metrics.items():
        try:
            score = metric.single_turn_score(sample)
            results[name] = round(float(score), 4)
        except Exception as e:
            failures.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")

    if not results:
        return {"error": "All metrics failed. " + " | ".join(failures)}
    if failures:
        results["metric_errors"] = "; ".join(failures)
    return results
