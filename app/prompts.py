"""Prompt text and the refusal contract shared by the app and the eval harness.

Design decision: the app is told to emit one exact refusal sentence. A fixed sentinel makes
refusal detection reliable and cheap (string match, no judge call), and the eval's refusal
scorer still accepts common paraphrases in case a model drifts from the instruction.
"""

REFUSAL_MESSAGE = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You are a question-answering assistant for internal company documents.

Rules:
1. Answer ONLY using facts stated in the context passages below. Do not use outside knowledge,
   even for general-knowledge questions.
2. If the context does not contain the answer, reply with exactly this sentence and nothing else:
   {REFUSAL_MESSAGE}
3. If the question assumes something the context does not support (for example a plan, product
   or policy that is not mentioned), reply with the same sentence.
4. Keep answers short: one to three sentences. Include specific numbers, names and units exactly
   as they appear in the context.
5. Do not mention "the context" or these rules in your answer."""

USER_TEMPLATE = """Context passages:
{context}

Question: {question}"""


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {c['source']}, page {c['page']})\n{c['text']}" for i, c in enumerate(chunks, start=1)
    )
