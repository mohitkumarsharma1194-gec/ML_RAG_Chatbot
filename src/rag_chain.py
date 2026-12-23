import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Import your working ONNX embedding class (works whether run from src/ or root)
try:
    from src.embedding_test import MiniLMONNXEmbeddings
except ImportError:
    from embedding_test import MiniLMONNXEmbeddings

# 1. Load and validate GROQ_API_KEY from the root .env file
load_dotenv()
if not os.getenv("GROQ_API_KEY"):
    raise ValueError(
        "GROQ_API_KEY is missing. Please add it to your root .env file before running."
    )

# 2. Verify ChromaDB folder exists before connecting
PERSIST_DIR = "chroma_db"
if not os.path.exists(PERSIST_DIR):
    raise FileNotFoundError(
        f"Vector database folder '{PERSIST_DIR}' not found. Run src/vector_store.py first."
    )

# 3. Connect to your existing ChromaDB vector store (1,166 textbook chunks)
embedding_model = MiniLMONNXEmbeddings()
vector_store = Chroma(
    collection_name="ml_textbook",
    embedding_function=embedding_model,
    persist_directory=PERSIST_DIR,
)

if vector_store._collection.count() == 0:
    raise RuntimeError(
        "ChromaDB collection 'ml_textbook' is empty. Re-run your ingestion script."
    )

# 4. Upgrade Retriever to MMR (Maximal Marginal Relevance) for diverse, high-quality context
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,           # Final chunks sent to the LLM
        "fetch_k": 12,    # Candidate pool examined before picking the 4 most diverse chunks
        "lambda_mult": 0.7,  # Balance: 1.0 = pure similarity, 0.0 = pure diversity
    },
)

# 5. Helper functions for formatting context, sources, and math notation
def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def extract_sources(docs) -> tuple[list[int], list[dict]]:
    pages = set()
    excerpts = []
    for doc in docs:
        page = doc.metadata.get("page")
        page_num = page + 1 if isinstance(page, int) else None
        if page_num is not None:
            pages.add(page_num)
        excerpts.append({
            "page": page_num,
            "content": doc.page_content.strip(),
        })
    return sorted(pages), excerpts


def format_math_for_ui(text: str) -> str:
    # Convert LaTeX \[...\] and \(...\) to $$...$$ and $...$ so Streamlit renders equations cleanly
    return (
        text.replace(r"\[", "$$")
        .replace(r"\]", "$$")
        .replace(r"\(", "$")
        .replace(r"\)", "$")
    )


# 6. Verified RAG Prompt Template
NOT_FOUND_MESSAGE = (
    "I could not find the answer to this question in the provided textbook excerpts."
)

rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a helpful, beginner-friendly Machine Learning Tutor.\n"
            "Answer the student's question using ONLY the textbook context provided below.\n"
            "Rules:\n"
            "1. Keep your explanation clear, structured, and easy for a beginner to understand.\n"
            "2. Use $...$ for inline math and $$...$$ for standalone equations.\n"
            "3. Do not invent facts or use outside knowledge that is not in the context.\n"
            f"4. If the context does not contain the answer, say: '{NOT_FOUND_MESSAGE}'"
        ),
    ),
    (
        "human",
        (
            "Textbook Context:\n"
            "{context}\n\n"
            "Student Question:\n"
            "{question}"
        ),
    ),
])

# 7. Connect to Groq LLM (temperature=0 keeps answers factual to the textbook)
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_retries=2,
)

# 8. Generation chain (Prompt -> LLM -> Clean Plain Text)
answer_chain = rag_prompt | llm | StrOutputParser()


# 9. Production-ready tutor function with input validation and graceful error handling
def ask_tutor(question: str) -> dict:
    cleaned_question = (question or "").strip()

    # Guard against empty or ultra-short accidental inputs
    if not cleaned_question:
        return {
            "answer": "Please enter a machine learning question so I can search the textbook.",
            "pages": [],
            "excerpts": [],
            "error": True,
        }

    try:
        # Step A: Retrieve diverse, relevant textbook chunks via MMR
        docs = retriever.invoke(cleaned_question)
        if not docs:
            return {
                "answer": NOT_FOUND_MESSAGE,
                "pages": [],
                "excerpts": [],
                "error": False,
            }

        context = format_docs(docs)

        # Step B: Generate the textbook-grounded answer
        raw_answer = answer_chain.invoke({
            "context": context,
            "question": cleaned_question,
        })
        answer = format_math_for_ui(raw_answer)

        # Step C: Hide page citations if the question was not found in the textbook
        if "could not find the answer to this question in the provided textbook excerpts" in answer.lower():
            pages, excerpts = [], []
        else:
            pages, excerpts = extract_sources(docs)

        return {
            "answer": answer,
            "pages": pages,
            "excerpts": excerpts,
            "error": False,
        }

    except Exception as exc:
        return {
            "answer": (
                "Sorry, I ran into a temporary issue while answering your question. "
                f"Please check your internet connection or Groq API quota and try again.\n\nDetails: {exc}"
            ),
            "pages": [],
            "excerpts": [],
            "error": True,
        }


if __name__ == "__main__":
    test_questions = [
        "   ",  # Edge case 1: empty/whitespace input
        "What is the bias-variance tradeoff?",  # Edge case 2: deeper ML concept (tests MMR retrieval)
        "Who won the 2022 FIFA World Cup?",  # Edge case 3: out-of-textbook refusal check
    ]

    for i, question in enumerate(test_questions, start=1):
        print("=" * 60)
        print(f"Test {i} Question: {repr(question)}\n")
        result = ask_tutor(question)
        print("RAG Tutor Answer:")
        print(result["answer"])
        if result["pages"]:
            page_list = ", ".join(str(p) for p in result["pages"])
            print(f"\nSources: Machine Learning Textbook (PDF pages: {page_list})")
            print(f"Retrieved Excerpts: {len(result['excerpts'])} chunks")
        else:
            print("\nSources: None")
        print()