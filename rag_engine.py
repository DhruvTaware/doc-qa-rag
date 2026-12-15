import os
import time
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from vector_store import search_deep_context

load_dotenv()

# Reads from local .env first, falling back to Streamlit Cloud Secrets
api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")
groq_client = Groq(api_key=api_key)
LLM_MODEL = "openai/gpt-oss-120b"
MAX_DISTANCE_THRESHOLD = 0.88


def expand_user_query(query: str, chat_history: list[dict] | None = None) -> list[str]:
    """
    Expands a user question into 3 distinct search queries (including synonyms and conceptual keywords)
    so retrieval finds answers even when the PDF uses different terminology.
    """
    history_context = ""
    if chat_history:
        recent = [f"{m['role']}: {m['content'][:150]}" for m in chat_history[-2:]]
        history_context = "Recent conversation:\n" + "\n".join(recent) + "\n\n"

    prompt = f"""{history_context}User question: "{query}"

Generate 3 short, focused search queries to find the exact sections in a document that answer this question.
- Query 1: Core keywords and direct phrasing.
- Query 2: Academic/technical synonyms or section headings likely used in a report or textbook.
- Query 3: Related sub-concepts or details needed for a deep, complete answer.

Return ONLY the 3 queries, one per line, with no numbering or bullets."""

    try:
        resp = groq_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=120
        )
        lines = [line.strip("-•123. ").strip() for line in resp.choices[0].message.content.splitlines() if line.strip()]
        expanded = [query] + lines[:3]
        return list(dict.fromkeys(expanded))  # Deduplicate while preserving order
    except Exception:
        return [query]


def build_grounded_prompt(query: str, chunks: list[dict]) -> str:
    context_blocks = []
    for chunk in chunks:
        source = chunk["metadata"]["source"]
        page = chunk["metadata"]["page"]
        text = chunk["text"].strip()
        context_blocks.append(f"--- [File: {source} | Page: {page}] ---\n{text}")

    joined_context = "\n\n".join(context_blocks)

    return f"""DOCUMENT CONTENT (Ordered by Page):
{joined_context}

USER QUESTION:
{query}

INSTRUCTIONS:
1. Provide a thorough, deep, and comprehensive answer to the USER QUESTION in clear, natural language—just like ChatGPT or Gemini.
2. Synthesize information across all relevant pages provided above. Explain concepts clearly, include specific details, examples, architectures, numbers, or lists found in the text, and organize longer answers with clean headings or bullet points.
3. Base your answer strictly on the DOCUMENT CONTENT above. Do not fabricate facts outside the document.
4. Never use robotic phrases like "the excerpts you provided" or "the context blocks"—refer naturally to the document itself (e.g., "According to {chunks[0]['metadata']['source']} (Page {chunks[0]['metadata']['page']})...").
5. Cite the exact file name and page number smoothly at the end of paragraphs or sections, e.g., `(Filename.pdf, Page 14)`.
6. Only say "I couldn't find that information in the uploaded document." if the DOCUMENT CONTENT truly contains no relevant information to answer the question.
"""


def ask_document(
    query: str,
    collection_name: str = "pdf_docs",
    top_k: int = 12,
    distance_threshold: float = MAX_DISTANCE_THRESHOLD,
    source_filter: str | None = None,
    chat_history: list[dict] | None = None
) -> dict:
    start_time = time.perf_counter()

    # Step 1: Expand query into multiple semantic & keyword search angles
    expanded_queries = expand_user_query(query, chat_history=chat_history)

    # Step 2: Deep multi-query retrieval + neighbor page expansion
    retrieved_chunks = search_deep_context(
        expanded_queries,
        collection_name=collection_name,
        top_k=top_k,
        source_filter=source_filter
    )

    valid_chunks = [c for c in retrieved_chunks if c["distance"] <= distance_threshold]

    if not valid_chunks:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "answer": "I couldn't find that information in the uploaded document.",
            "citations": [],
            "retrieved_chunks": retrieved_chunks,
            "refused": True,
            "metrics": {
                "latency_ms": latency_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "best_distance": round(retrieved_chunks[0]["distance"], 4) if retrieved_chunks else None
            }
        }

    system_prompt = (
        "You are an expert AI research and document assistant. Your goal is to give deep, insightful, "
        "well-structured, and comprehensive answers grounded strictly in the provided document content."
    )

    messages = [{"role": "system", "content": system_prompt}]

    if chat_history:
        for past_msg in chat_history[-4:]:
            messages.append({"role": past_msg["role"], "content": past_msg["content"]})

    messages.append({"role": "user", "content": build_grounded_prompt(query, valid_chunks)})

    completion = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.2,
        max_tokens=1500
    )

    answer_text = completion.choices[0].message.content.strip()
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    is_refused = any(
        phrase in answer_text.lower()
        for phrase in ["couldn't find that information", "couldn't find any relevant", "i don't know", "do not contain"]
    )

    unique_citations = []
    if not is_refused:
        seen = set()
        # Sort citations by best similarity score so the most relevant pages appear first
        for c in sorted(valid_chunks, key=lambda x: x["distance"]):
            key = (c["metadata"]["source"], c["metadata"]["page"])
            if key not in seen:
                seen.add(key)
                unique_citations.append({
                    "source": key[0],
                    "page": key[1],
                    "distance": round(c["distance"], 4)
                })

    return {
        "answer": answer_text,
        "citations": unique_citations,
        "retrieved_chunks": valid_chunks,
        "refused": is_refused,
        "metrics": {
            "latency_ms": latency_ms,
            "prompt_tokens": completion.usage.prompt_tokens,
            "completion_tokens": completion.usage.completion_tokens,
            "best_distance": round(min(c["distance"] for c in valid_chunks), 4)
        }
    }