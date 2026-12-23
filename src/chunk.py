from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Load PDF
pdf_path = "data/machine_learning.pdf"

loader = PyPDFLoader(pdf_path)
documents = loader.load()

# Step 2: Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# Step 3: Split documents into chunks
chunks = text_splitter.split_documents(documents)

# Step 4: Display results
print("Total Pages:", len(documents))
print("Total Chunks:", len(chunks))

print("\nFirst Chunk:\n")
print(chunks[0].page_content)

print("\nFirst Chunk Metadata:\n")
print(chunks[0].metadata)