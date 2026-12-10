from langchain_community.document_loaders import TextLoader, PyPDFLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_cohere import CohereEmbeddings 
from langchain_core.vectorstores import InMemoryVectorStore
from dotenv import load_dotenv
import os

load_dotenv()


# loader = TextLoader(
#     file_path="data/indian_cricketers.txt",
#     encoding="utf-8"
#     )
# data = loader.load()
# print(data[0].page_content)

#text base pdf loader - PyPDFLoader 
loader = PyPDFLoader(
    file_path="data/notes.pdf"
)
docs = loader.load()
 
#chunking 
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)
# print(len(chunks))
# print(chunks[0].page_content)

#embeddings

# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

#cohere embeddings 
embeddings = CohereEmbeddings(
    model="embed-v4.0",
    cohere_api_key=os.getenv("COHERE_API_KEY")
)

vector_store = InMemoryVectorStore.from_documents(documents=chunks, embedding=embeddings)

similar_chunks = vector_store.similarity_search("what is RAG")
