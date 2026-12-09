

from langchain_community.document_loaders import TextLoader, PyPDFLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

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
print(len(chunks))
print(chunks[0].page_content)

