
from langchain_chroma import Chroma
from chunk import chunks
from embedding_test import MiniLMONNXEmbeddings

# Load embedding model
embedding_model = MiniLMONNXEmbeddings()

# Connect to the existing ChromaDB collection
vector_store = Chroma(
    collection_name="ml_textbook",
    embedding_function=embedding_model,
    persist_directory="chroma_db"
)

print("Connected to existing vector database!")
print("Total vectors:", vector_store._collection.count())

# Test similarity search

query = "What is supervised learning?"

results = vector_store.similarity_search(
    query,
    k=3
)

print("\nUser Question:", query)
print("\nTop 3 Relevant Textbook Chunks:\n")

for i, doc in enumerate(results, start=1):

    print(f"\n--- Result {i} ---")
    print("Page:", doc.metadata.get("page_label"))
    print("Content:")
    print(doc.page_content[:500])
    print("-" * 50)


