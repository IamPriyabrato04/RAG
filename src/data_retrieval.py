import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

env_path = Path(".") / ".env"
load_dotenv(env_path)
SECRET_KEY = os.getenv("GOOGLE_API_KEY")
print("SECRET KEY : ", SECRET_KEY)

persistent_directory = "./chroma_db"

file_path = "data/data_eval/retrieval_benchmark.jsonl"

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


# def run_retrieval_on_benchmark_json(file_path: str):
#     benchmark_data = pd.read_json(file_path, lines=True)
#     # for query in benchmark_data["question"]:
#     #    # converting vectorstore to retriever
#     #    retriever = vectorstore.as_retriever(
#     #       search_type="similarity_score_threshold",
#     #       search_kwargs={"k": 5, "score_threshold": 0.35},
#     #    )
#     #    # retreiving docs
#     #    retrieved_docs = retriever.invoke(query)
#     #    print(retrieved_docs)
#     # converting vectorstore to retriever
#     retriever = vectorstore.as_retriever(
#         search_type="similarity_score_threshold",
#         search_kwargs={"k": 5, "score_threshold": 0.35},
#     )
#     # retreiving docs
#     query = benchmark_data["question"][0]
#     print("QUESTION : ", query)
#     retrieved_docs = retriever.invoke(query)
#     print(f"Retrieved {len(retrieved_docs)} documents.")
#     for i, doc in enumerate(retrieved_docs):
#         print(f"Retrieved Document {i + 1}:\n")
#         print(f"Content: {doc.page_content}\n")
#         print(f"Metadata: {doc.metadata}\n")


# run_retrieval_on_benchmark_json(file_path)

benchmark_data = pd.read_json(file_path, lines=True)
query = benchmark_data["question"][0]
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 5, "score_threshold": 0.35},
)
retrieved_docs = retriever.invoke(query)
print(f"Retrieved {len(retrieved_docs)} documents.")

# TODO: Call LLM and pass the query and retrieved docs to answer the query
combined_query = f"""Based on the following documents, please answer the question: {query}
    
    Documents:
    {chr[10].join([f"- {doc.page_content}" for doc in retrieved_docs])}

    Please provide a clear, helpful answer to the question, but do not include any information that is not present in the provided documents.
    If you cannot find the answer in the provided documents, please say so.
    """

# LLM instance
model = init_chat_model(
    model="google_genai:gemini-2.5-flash-lite",
    model_provider="gemini",
    temperature=0.1,
    api_key=os.getenv("GOOGLE_API_KEY"),
    max_tokens=200,
    max_retries=1,
)

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=combined_query),
]

# invoke the model
response = model.invoke(messages)
print("Response: ", response)
