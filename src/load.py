
# Import PDF Loader
from langchain_community.document_loaders import PyPDFLoader

# Define PDF path
pdf_path = "data/machine_learning.pdf"

# Create PDF loader
loader = PyPDFLoader(pdf_path)

# Load PDF content
documents = loader.load()

# Display total pages
print("Total Pages:", len(documents))

# Display first page content
print("\nFirst Page Content:\n")
print(documents[0].page_content)

# Display metadata
print("\nMetadata:\n")
print(documents[0].metadata)
