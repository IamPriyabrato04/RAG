import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

env_path = Path(".") / ".env"
load_dotenv(env_path)
SECRET_KEY = os.getenv("GOOGLE_API_KEY")
print("SECRET KEY : ", SECRET_KEY)

# ========== step:1 => Data Ingestion: =========

# Loading the document
folder_path = Path("data") / "data_src" / "temp"


def load_all_docs(folder_path: str) -> list[Document]:
    """
    Load all PDF documents from the specified folder.
    """
    all_docs = []
    for file_path in os.listdir(folder_path):
        print(f"File path: {file_path}")
        if file_path.endswith(".pdf"):
            loader = PyMuPDFLoader(
                os.path.join(folder_path, file_path),
                extract_images=True,
                extract_tables="markdown",
            )
            docs = loader.load()
        elif file_path.endswith(".txt"):
            loader = TextLoader(os.path.join(folder_path, file_path))
            docs = loader.load()

        all_docs.extend(docs)
    return all_docs


# loading all the docs using this function
docs = load_all_docs(folder_path)

# inspecting the first page/document:
first_doc = docs[0]
print(f"Number of pages: {len(docs)}")

# ========== step:2 => Text Spliting/Chunking: ==========

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1400,  # ~200-250 words per chunk
    chunk_overlap=0,  # ~25-30 words overlap
    separators=["\n\n", "\n", " ", ""],  # Tries to split on paragraphs first
)
splitted_docs = text_splitter.split_documents(docs)
print(f"Split documentation into {len(splitted_docs)} chunks.")

# for i in range(len(splitted_docs)):
#    print(f"Chunk {i}: {splitted_docs[i].page_content}\n")

# ======== step:3 => Creating Embeddings and Vector Store: ==========

# --------- loading the embedding model -----

# TODO:SEND THE CHUNKS TO EMBEDDING MODEL IN THE FORM OF BATCHES BECAUSE THE MODEL HAS 100 REQUEST PER MINUTE LIMIT
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-2", api_key=SECRET_KEY
)

# Create the Chroma vector store
vectorstore = Chroma(
    collection_name="data_collection",
    persist_directory="./chroma_db",
    embedding_function=embeddings,
)

# Adding the chunks to the vector store
vectorstore.add_documents(splitted_docs)
print("Documents added to the vector store.")

print(f"vector db: {vectorstore}")
