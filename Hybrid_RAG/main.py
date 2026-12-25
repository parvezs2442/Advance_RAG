

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from qdrant_client import QdrantClient
from qdrant_client import models
from qdrant_client.http.models import Distance, VectorParams
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")
cohere_api_key = os.getenv("COHERE_API_KEY")


CHUNK_SIZE=600
CHUNK_OVERLAP=200
QDRANT_URL = "http://localhost:6333"
COLLECTION = "hyb_rag"
DIM = 1024

qdrant_client = QdrantClient(url=QDRANT_URL)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)
 
#data load
loader = PyMuPDFLoader(file_path="data/Knowledge_Base.pdf")
docs = loader.load()
print(len(docs))

#splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)
chunks = splitter.split_documents(docs)
print(len(chunks))

#embeddings
embeddings = CohereEmbeddings(
    model="embed-english-v3.0"
    )


#vector store
if not qdrant_client.collection_exists(COLLECTION):
    qdrant_client.create_collection(
        collection_name=COLLECTION,
        vectors_config= {"dense": models.VectorParams(size=DIM, distance= models.Distance.COSINE)},
        sparse_vectors_config= {"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)}
    )

#extract text from chunks 
texts = []
for chunk in chunks:
    texts.append(chunk.page_content)

vectors = embeddings.embed_documents(texts)
print(len(vectors))

#insert sparse and dense data embeddings in drant db
points = []
for i, vector in enumerate(vectors):
    payload = { **chunks[i].metadata,"text": texts[i] }
    point = models.PointStruct(
    id=i,
    vector={
        "dense": vector,
        "bm25": models.Document(
            text=texts[i],
            model="Qdrant/bm25"
        )
    },
    payload=payload
    )
    points.append(point)

qdrant_client.upsert(collection_name=COLLECTION, points=points)
print("Data stored in DB")


#hybrid search implementation

def hybrid_search(query, k=5):
    q_vec = embeddings.embed_query(query)

    records = qdrant_client.query_points(
        collection_name=COLLECTION,
        prefetch=[
            models.Prefetch(
                query=q_vec,
                using="dense",
                limit=20
            ),
            models.Prefetch(
                query=models.Document(
                    text=query,
                    model="Qdrant/bm25"
                ),
                using="bm25",
                limit=20
            )
        ],
        query=models.FusionQuery(
            fusion=models.Fusion.RRF
        ),
        limit=k,
        with_payload=True
    )

    return records.points

query = "What is the topic of this document"
relevant_chunks = hybrid_search(query)

context =""
for chunk in relevant_chunks:
    context += chunk.payload.get("text") + "\n"

#system prompt
prompt = f"""
        You are a RAG Assistant that give answers on the user's query , You only give answers from the context you have
        context ={context}
        query ={query}

"""
result = llm.invoke(prompt)
print(result.content[0]["text"])