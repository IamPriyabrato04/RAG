from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import getpass
import os

if not os.environ.get("GOOGLE_API_KEY"):
   os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter API key for Google Gemini: ")
   
# step:1 => Data Ingestion:
# Loading the document
file_path="data/resume_updated_v5 (2).pdf"
loader = PyMuPDFLoader(file_path, extract_images=True, extract_tables="markdown")

docs = loader.load()

# inspecting the first page/document:
first_doc = docs[0]
print("Number of pages: %d" % len(docs))

# step:2 => Text Spliting/Chunking:
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,     # ~200-250 words per chunk
    chunk_overlap=150,    # ~25-30 words overlap
    separators=["\n\n", "\n", " ", ""]  # Tries to split on paragraphs first
)
splitted_docs = text_splitter.split_documents(docs)
print("Number of split documents: %d" % len(splitted_docs))

#for i in range(0, len(splitted_docs)):
#   print("Chunk %d: %s\n" % (i, splitted_docs[i].page_content))

# step:3 => Creating Embeddings and Vector Store:
embeddings = GoogleGenerativeAIEmbeddings(model="model/gemini-embedding-2")

