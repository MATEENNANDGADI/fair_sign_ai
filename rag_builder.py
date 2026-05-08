import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter  # <-- This is the fixed line!
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Define Directories
DATA_DIR = "./legal_data"
DB_PATH = "./chroma_db"

print("Starting Universal RAG Database construction...")

# 2. Find all PDFs in the folder
pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))

if not pdf_files:
    print(f"Error: No PDFs found in {DATA_DIR}")
    exit()

# 3. Load and Tag all pages
all_pages = []
for pdf_path in pdf_files:
    filename = os.path.basename(pdf_path)
    print(f"Reading: {filename}...")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    
    # Tagging metadata for Universal Architecture
    for page in pages:
        if "GOVT_" in filename:
            page.metadata["source_type"] = "Jurisdictional_Law"
            
    all_pages.extend(pages)

print(f"\nTotal pages loaded across all documents: {len(all_pages)}")

# 4. Chunk the text
text_splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
chunks = text_splitter.split_documents(all_pages)
print(f"Split documents into {len(chunks)} chunks.")

# 5. Create Embeddings
print("Loading embedding model (all-MiniLM-L6-v2)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 6. Store in ChromaDB
print("Cooking the database! This will take a few minutes as it processes thousands of pages...")
vector_db = Chroma.from_documents(
    documents=chunks, 
    embedding=embeddings, 
    persist_directory=DB_PATH
)

print(f"\nSuccess! RAG Database built and saved to {DB_PATH}")