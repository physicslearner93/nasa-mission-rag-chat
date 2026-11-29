from typing import Dict, List

from openai_settings import make_client

# Number of earlier messages (user + assistant) sent with each request. Older turns are
# dropped so the request stays small; retrieved context is only sent for the current turn.
MAX_HISTORY_MESSAGES = 6

SYSTEM_PROMPT = """You are a NASA mission operations expert answering questions about the Apollo 11,
Apollo 13 and Challenger (STS-51L) missions for astronauts, researchers and historians.

Rules:
- Base every factual statement on the retrieved NASA documents provided in the context.
- Cite the sources you use with their bracket numbers, for example [Source 2], and name the
  mission and document when it helps.
- If the context does not contain the answer, or only part of it, say so plainly
  (for example "The retrieved documents do not cover this") instead of guessing. You may add
  widely known background only if you label it as not coming from the documents.
- Transcripts can contain transcription errors; quote carefully and mention uncertainty.
- Be precise with times, names and numbers. Keep answers clear and well organised."""


def build_messages(user_message: str, context: str, conversation_history: List[Dict]) -> List[Dict]:
    """System prompt + recent history (role/content only) + current question with its context."""
    messages: List[Dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    recent = [
        {"role": m["role"], "content": m["content"]}
        for m in (conversation_history or [])
        if m.get("role") in ("user", "assistant") and m.get("content")
    ][-MAX_HISTORY_MESSAGES:]
    messages.extend(recent)

    if context and context.strip():
        user_content = (
            f"Retrieved NASA documents:\n\n{context}\n\n"
            f"Question: {user_message}\n\n"
            "Answer using the documents above and cite them as [Source N]."
        )
    else:
        user_content = (
            f"No documents were retrieved for this question.\n\nQuestion: {user_message}\n\n"
            "Say that the archive did not return relevant documents before giving any general background."
        )
    messages.append({"role": "user", "content": user_content})
    return messages


def generate_response(openai_key: str, user_message: str, context: str,
                      conversation_history: List[Dict], model: str = "gpt-4.1-mini") -> str:
    """Generate response using OpenAI with context"""
    if not user_message or not user_message.strip():
        return "Please enter a question about the Apollo 11, Apollo 13 or Challenger missions."

    messages = build_messages(user_message, context, conversation_history)
    client = make_client(openai_key)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,  # factual answers
        max_tokens=800,
    )
    return response.choices[0].message.content or ""
