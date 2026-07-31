import os
import pandas as pd
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

env_path = Path(".") / ".env"
load_dotenv(env_path)
SECRET_KEY = os.getenv("GOOGLE_API_KEY")
print("SECRET KEY : ", SECRET_KEY)

persistent_directory = "./chroma_db"

# embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-2", api_key=SECRET_KEY
)

# loading vector store
vectorstore = Chroma(
    collection_name="data_collection",
    persist_directory=persistent_directory,
    embedding_function=embeddings,
)


def run_retrieval_on_benchmark_json(file_path: str):
    benchmark_data = pd.read_json(file_path, lines=True)
    # for query in benchmark_data["question"]:
    #    # converting vectorstore to retriever
    #    retriever = vectorstore.as_retriever(
    #       search_type="similarity_score_threshold",
    #       search_kwargs={"k": 5, "score_threshold": 0.35},
    #    )
    #    # retreiving docs
    #    retrieved_docs = retriever.invoke(query)
    #    print(retrieved_docs)
    # converting vectorstore to retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 5, "score_threshold": 0.35},
    )
    # retreiving docs
    query = benchmark_data["question"][0]
    print("QUESTION : ", query)
    retrieved_docs = retriever.invoke(query)
    print(f"Retrieved {len(retrieved_docs)} documents.")
    for i, doc in enumerate(retrieved_docs):
        print(f"Retrieved Document {i + 1}:\n")
        print(f"Content: {doc.page_content}\n")
        print(f"Metadata: {doc.metadata}\n")


run_retrieval_on_benchmark_json("data/data_eval/retrieval_benchmark.jsonl")
