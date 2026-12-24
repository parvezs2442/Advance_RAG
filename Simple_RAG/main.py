
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv
import os
load_dotenv()

Google_api_key = os.getenv("GOOGLE_API_KEY")
Cohere_api_key = os.getenv("COHERE_API_KEY")


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

#Ingestion 

loader = PyMuPDFLoader(file_path="data/RAG_Dummy_Knowledge_Base_10_Pages.pdf")
docs = loader.load()
print(len(docs))

splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=200
)
chunks = splitter.split_documents(documents=docs)
print(len(chunks))

embeddings = CohereEmbeddings(model="embed-english-v3.0")

vector_store = InMemoryVectorStore.from_documents(
    documents=chunks, embedding=embeddings
    )


"""Retrieval"""

query = "What is the name of Company and What is this company for"
similar_chunks = vector_store.similarity_search(query)

#extract only page content from relevant chunks for llm
context = ""
for chunk in similar_chunks:
    context += chunk.page_content + "\n\n"

# print(context)

#system prompt
prompt = f"""
        You are a RAG Assistant that give answers on the user's query , You only give answers from the context you have,
        If the information is not present in context , don't give random answers
        just say that the information is not present in the context provvided.

        context ={context}
        query ={query}

"""
result = llm.invoke(prompt)
print(result.content[0]["text"])



