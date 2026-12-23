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

# 1. Load GROQ_API_KEY securely from the root .env file
load_dotenv()

# 2. Connect to your existing ChromaDB vector store (1,166 textbook chunks)
embedding_model = MiniLMONNXEmbeddings()
vector_store = Chroma(
    collection_name="ml_textbook",
    embedding_function=embedding_model,
    persist_directory="chroma_db",
)

# 3. Turn the vector store into a Retriever (fetches the top 3 matching chunks)
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},
)

# 4. Helper function to combine retrieved chunks into one clean text block
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 5. Helper function to extract unique, sorted PDF page numbers from chunk metadata
def extract_pages(docs):
    pages = set()
    for doc in docs:
        page = doc.metadata.get("page")
        if isinstance(page, int):
            # PyPDFLoader starts counting at page 0, so +1 converts it to standard PDF page numbers
            pages.add(page + 1)
    return sorted(pages)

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
            "2. Do not invent facts or use outside knowledge that is not in the context.\n"
            f"3. If the context does not contain the answer, say: '{NOT_FOUND_MESSAGE}'"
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
)

# 8. Generation chain (Prompt -> LLM -> Clean Plain Text)
answer_chain = rag_prompt | llm | StrOutputParser()

# 9. Reusable function that returns BOTH the answer and its textbook page references
def ask_tutor(question: str) -> dict:
    # Step A: Retrieve matching chunks (which carry page metadata)
    docs = retriever.invoke(question)
    context = format_docs(docs)

    # Step B: Generate the textbook-grounded answer
    answer = answer_chain.invoke({
        "context": context,
        "question": question,
    })

    # Step C: Hide page citations if the question was not found in the textbook
    if "could not find the answer to this question in the provided textbook excerpts" in answer.lower():
        pages = []
    else:
        pages = extract_pages(docs)

    return {
        "answer": answer,
        "pages": pages,
    }


if __name__ == "__main__":
    test_questions = [
        "What is overfitting in machine learning?",
        "What is the capital of France?",
    ]

    for question in test_questions:
        print("=" * 60)
        print(f"Question: {question}\n")
        result = ask_tutor(question)
        print("RAG Tutor Answer:")
        print(result["answer"])
        if result["pages"]:
            page_list = ", ".join(str(p) for p in result["pages"])
            print(f"\nSources: Machine Learning Textbook (PDF pages: {page_list})")
        else:
            print("\nSources: None (not found in textbook)")
        print()