import chromadb
from chromadb.config import Settings
from typing import Dict, List, Optional
from pathlib import Path

from openai_settings import EMBEDDING_MODEL, make_client

MAX_CHUNK_CHARS_IN_CONTEXT = 1500


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")

    # Look for ChromaDB directories: folders whose name contains "chroma"
    chroma_dirs = [d for d in current_dir.iterdir() if d.is_dir() and "chroma" in d.name.lower()]

    for chroma_dir in chroma_dirs:
        try:
            client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))
            collections = client.list_collections()
            for collection in collections:
                name = collection.name if hasattr(collection, "name") else str(collection)
                key = f"{chroma_dir.name}::{name}"
                try:
                    count = client.get_collection(name).count()
                except Exception:
                    count = "unknown"
                backends[key] = {
                    "directory": str(chroma_dir),
                    "collection_name": name,
                    "display_name": f"{name} ({chroma_dir.name}, {count} chunks)",
                    "document_count": str(count),
                }
        except Exception as e:
            backends[f"{chroma_dir.name}::error"] = {
                "directory": str(chroma_dir),
                "collection_name": "",
                "display_name": f"{chroma_dir.name} (unavailable: {str(e)[:60]})",
                "document_count": "0",
            }

    return backends


def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)

    Returns (collection, success, error_message), the shape chat.py expects."""
    try:
        client = chromadb.PersistentClient(path=chroma_dir, settings=Settings(anonymized_telemetry=False))
        collection = client.get_collection(collection_name)
        return collection, True, None
    except Exception as e:
        return None, False, str(e)


def embed_query(query: str) -> List[float]:
    """Embed the user question with the same model used to build the collection."""
    client = make_client()
    return client.embeddings.create(model=EMBEDDING_MODEL, input=[query]).data[0].embedding


def retrieve_documents(collection, query: str, n_results: int = 3,
                       mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""
    if not query or not query.strip():
        return None

    where = None
    if mission_filter and mission_filter.lower() not in ("all", "all missions", "any", ""):
        where = {"mission": mission_filter}

    # Ask for extra results so duplicates can be dropped and still return n_results
    raw = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=max(1, n_results) * 2,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    docs = raw.get("documents", [[]])[0]
    metas = raw.get("metadatas", [[]])[0]
    dists = raw.get("distances", [[]])[0]
    ids = raw.get("ids", [[]])[0]

    # Sort by distance (closest first) and remove repeated snippets
    seen, keep = set(), []
    for doc, meta, dist, doc_id in sorted(zip(docs, metas, dists, ids), key=lambda t: t[2]):
        fingerprint = " ".join(doc.split())[:300]
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        keep.append((doc, meta, dist, doc_id))
        if len(keep) == n_results:
            break

    return {
        "ids": [[k[3] for k in keep]],
        "documents": [[k[0] for k in keep]],
        "metadatas": [[k[1] for k in keep]],
        "distances": [[k[2] for k in keep]],
    }


def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""

    context_parts = ["The following excerpts were retrieved from NASA mission archives:"]

    for i, (doc, metadata) in enumerate(zip(documents, metadatas), start=1):
        metadata = metadata or {}
        mission = str(metadata.get("mission", "unknown mission")).replace("_", " ").title()
        source = metadata.get("source", "unknown source")
        category = str(metadata.get("document_category", "document")).replace("_", " ").title()

        context_parts.append(f"\n----- [Source {i}] {mission} | {category} | {source} -----")
        text = doc if len(doc) <= MAX_CHUNK_CHARS_IN_CONTEXT else doc[:MAX_CHUNK_CHARS_IN_CONTEXT] + " ..."
        context_parts.append(text)

    return "\n".join(context_parts)
