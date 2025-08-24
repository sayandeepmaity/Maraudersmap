import os
import sys
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Pinecone as LC_Pinecone

# ----------------------------
# Load .env from root folder
# ----------------------------
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(ROOT_DIR, ".env"))

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENV")
INDEX_NAME = os.getenv("INDEX_NAME", "amar-sahayak")

if not PINECONE_API_KEY or not PINECONE_ENV:
    raise ValueError("PINECONE_API_KEY and PINECONE_ENVIRONMENT must be set in .env")

# ----------------------------
# Initialize Pinecone client
# ----------------------------
pc = Pinecone(api_key=PINECONE_API_KEY)

# ----------------------------
# Create index if it doesn't exist
# ----------------------------
if INDEX_NAME not in pc.list_indexes().names():
    print(f"Creating Pinecone index '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric='cosine',
        spec=ServerlessSpec(
            cloud='aws',
            region=PINECONE_ENV
        )
    )
else:
    print(f"Pinecone index '{INDEX_NAME}' already exists.")

# ----------------------------
# Load PDF documents
# ----------------------------
DATA_PATH = os.path.join(ROOT_DIR, "admin_portal", "data")
os.makedirs(DATA_PATH, exist_ok=True)

loader = DirectoryLoader(DATA_PATH, glob="*.pdf", loader_cls=PyPDFLoader)
documents = loader.load()
print(f"Loaded {len(documents)} PDF pages from '{DATA_PATH}'.")

if not documents:
    print("No PDFs found. Exiting...")
    sys.exit()

# ----------------------------
# Split documents into chunks
# ----------------------------
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
text_chunks = text_splitter.split_documents(documents)
print(f"Created {len(text_chunks)} text chunks.")

# ----------------------------
# Create embeddings
# ----------------------------
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ----------------------------
# Upload to Pinecone using LangChain wrapper
# ----------------------------
db = LC_Pinecone.from_documents(text_chunks, embedding_model, index_name=INDEX_NAME)
print("✅ Documents uploaded to Pinecone successfully!")

# ----------------------------
# Optional: print vector count
# ----------------------------
index_stats = pc.describe_index(index_name=INDEX_NAME)
print(f"Index '{INDEX_NAME}' currently has {index_stats['total_vector_count']} vectors.")
