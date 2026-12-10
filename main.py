from langchain_community.document_loaders import TextLoader, PyPDFLoader, PyMuPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_cohere import CohereEmbeddings 
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import os

load_dotenv()


#load documents
pdf_loader = PyPDFLoader(file_path="data/notes.pdf")
docs = pdf_loader.load()
# print(len(docs))

webLoader = WebBaseLoader(web_path="https://en.wikipedia.org/wiki/Virat_Kohli")
web_docs = webLoader.load()

docs.extend(web_docs)
# print(len(docs))

#splitt documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(documents=docs)

#embeddings
embeddings = CohereEmbeddings(
    model="embed-v4.0"
)

#vector store
vector_store = InMemoryVectorStore.from_documents(documents=chunks, embedding=embeddings)

#similarity search
query = "Who is the name of person we are searching for ?"
relevant_chunks = vector_store.similarity_search(query)

#get the content/text from relevant chunks
context = ""
for chunk in relevant_chunks:
    context += chunk.page_content + "\n\n"

prompt = f"""
        You are a RAG assistant. You only answer the user query with the context provided. If answer is not present in the context 
        then simply say that the anser is not present in the documents

        query = {query}

        context = {context}
"""


#llm 
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY")
    )

llm_response = llm.invoke(prompt)
print(f"llm answer - {llm_response.content}")