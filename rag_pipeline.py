import os
from groq import Groq
from retrieve import retrieve   # import our retrieval function from Step 2
from dotenv import load_dotenv
load_dotenv()   # loads GROQ_API_KEY from .env file automatically

# ── Configuration ──────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL          ="llama-3.3-70b-versatile"
TOP_K              = 3      # how many chunks to retrieve
SCORE_THRESHOLD    = 0.3    # minimum similarity (lower = more lenient)




# ── The strict RAG system prompt ───────────────────────────
# This is what makes it RAG and NOT just a chatbot.
# The LLM is ONLY allowed to use the provided context.
SYSTEM_PROMPT = """You are a helpful HR assistant for TechNova Solutions.
You MUST answer questions using ONLY the context provided below.
If the answer is not present in the context, respond with:
"I don't have that information in the company handbook."
Do NOT use any outside knowledge. Do NOT guess or make up answers.
Be concise, clear, and professional."""


# ── LLM call via OpenRouter ─────────────────────────────────
def call_llm(system: str, user: str) -> str:
    """Send prompt to LLaMA via Groq and return response."""
    client = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content.strip()


# ── The core RAG function ───────────────────────────────────
def ask(question: str, verbose: bool = False) -> str:

    # ── Step A: Retrieve relevant chunks ──────────────────
    chunks = retrieve(question, top_k=TOP_K, threshold=SCORE_THRESHOLD)

    if not chunks:
        return ("I couldn't find any relevant information in the company handbook "
                "for your question. Please try rephrasing.")

    # ── Step B: Show retrieved chunks (if verbose mode) ───
    if verbose:
        print(f"\n📚 Retrieved {len(chunks)} relevant chunk(s):")
        for i, c in enumerate(chunks, 1):
            print(f"\n  [{i}] Similarity score: {c['score']}")
            print(f"       {c['text'][:250]}...")
        print()

    # ── Step C: Build the prompt ───────────────────────────
    # We inject the retrieved chunks as "context" into the prompt.
    # The LLM reads this context and answers ONLY from it.
    context_text = "\n\n---\n\n".join(
        f"[Chunk {i+1}]:\n{c['text']}" for i, c in enumerate(chunks)
    )

    user_prompt = f"""Use the following context from the TechNova Employee Handbook to answer the question.

CONTEXT:
{context_text}

QUESTION:
{question}

ANSWER:"""

    # ── Step D: Call the LLM with context + question ──────
    answer = call_llm(SYSTEM_PROMPT, user_prompt)
    return answer


# ── Interactive chat loop ───────────────────────────────────
def run():
    print("\n" + "═" * 58)
    print("  📖  TechNova HR Assistant  (RAG Pipeline)")
    print("  Powered by: FastEmbed + Qdrant + LLaMA via OpenRouter")
    print("  Type 'verbose' to toggle chunk display | 'quit' to exit")
    print("═" * 58)
    print("\n💡 Try asking:")
    print("   • How many sick leaves do employees get?")
    print("   • What is the notice period for resignation?")
    print("   • Does TechNova provide health insurance?")
    print("   • What are the working hours?")
    print("   • Tell me about the performance review process\n")

    verbose = False   # toggle with 'verbose' command

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("👋 Goodbye!")
            break
        if user_input.lower() == "verbose":
            verbose = not verbose
            print(f"📊 Verbose mode {'ON — you will see retrieved chunks' if verbose else 'OFF'}\n")
            continue

        print("\n🔍 Searching handbook...\n")
        answer = ask(user_input, verbose=verbose)
        print(f"🤖 Assistant: {answer}\n")


if __name__ == "__main__":
    run()
