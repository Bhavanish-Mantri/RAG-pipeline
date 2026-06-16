import google.generativeai as genai
import src.config as config

def init_gemini():
    """Configure Google Gemini API."""
    if not config.GEMINI_API_KEY or config.GEMINI_API_KEY == "your_gemini_api_key_here":
        print("WARNING: GEMINI_API_KEY is not set in environment or .env file.")
        return False
    genai.configure(api_key=config.GEMINI_API_KEY)
    return True

def generate_answer(question: str, context_chunks: list[dict]) -> str:
    """Generate answer from context using Gemini 1.5 Flash."""
    initialized = init_gemini()
    if not initialized:
        return "System configuration error: Gemini API key is missing. Please set GEMINI_API_KEY in your .env file."

    # If context is empty, fallback immediately
    if not context_chunks:
        return "I don't know."

    # Format retrieved context
    formatted_context = ""
    for idx, chunk in enumerate(context_chunks):
        formatted_context += f"Source: {chunk.get('source')}\nContent: {chunk.get('text')}\n\n"

    prompt = f"""You are a helpful assistant. Use ONLY the provided context to answer the question.
If the context does not contain the answer, or if you are not absolutely sure about the answer based on the context, say "I don't know." and nothing else.
Do not make up facts, do not use external knowledge, and do not extrapolate.

Context:
{formatted_context}

Question:
{question}

Answer:"""

    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(prompt)
        answer = response.text.strip()
        return answer
    except Exception as e:
        print(f"Error calling Gemini API: {e}")
        return f"Error generating answer: {str(e)}"
