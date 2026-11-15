from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient, models
from langchain_cohere import CohereEmbeddings

from dotenv import load_dotenv
import os

load_dotenv()

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

if not GROQ_API_KEY or not COHERE_API_KEY:
    raise ValueError("Missing API keys in .env file")

# Configuration
COLLECTION = "hybrid_rag"
EMBED_MODEL = "embed-v4.0"
DIM = 1536

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# Clients
embeddings = CohereEmbeddings(
    model=EMBED_MODEL,
    cohere_api_key=COHERE_API_KEY
)

qdr = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
    )

# LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY
)

# PDF Loader
pdf_path = "data/notes.pdf"
loader = PyMuPDFLoader(file_path=pdf_path)
documents = loader.load()
print(f"Total pages: {len(documents)}")

# Chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)
chunks = splitter.split_documents(documents)
print(f"Total Chunks: {len(chunks)}")

# Qdrant Collection
if not qdr.collection_exists(COLLECTION):
    qdr.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": models.VectorParams(
                size=DIM,
                distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        }
    )

    print("Collection created successfully!")

else:
    print("Collection already exists!")


#create embeddings and store in vector
texts = []
for chunk in chunks:
    texts.append(chunk.page_content)

vectors = embeddings.embed_documents(texts)



#store vectors and bm25 data into database

points = []
for i, vector in enumerate(vectors):
    payload = {**chunks[i].metadata, 'text':texts[i]}
    point = models.PointStruct(
        id=1,
        vector={
            "dense":vector,
            "bm25":models.Document(text=texts[i], model="Qdrant/bm25")
        },
        payload=payload
    )
    points.append(point)

qdr.upsert(collection_name=COLLECTION, points=points)
print("Data Stored in DB")


# Hybrid Retrieval Implementation

def hybrid_search(query, k=5):
    q_vectors = embeddings.embed_query(query)
    records = qdr.query_points(
        collection_name=COLLECTION,
        prefetch=[
            models.Prefetch(
                 query=q_vectors,
                 using="dense",
                 limit=10
            ),
            models.Prefetch(
                query=models.Document(text=query, model="Qdrant/bm25"),
                using="bm25", limit=20
            )
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=k, with_payload=True
    )
    return records.points

query = "What is ybrid search in RAG"
chunks = hybrid_search(query)

context = ""
for chunk in chunks:
    context += chunk.payload.get("text") + "\n"


#prompt
prompt = f"""
You always answer for user question based on the provided context.

Question:{query}

Context:{context}
"""


res = llm.invoke(prompt)
print(res.content)