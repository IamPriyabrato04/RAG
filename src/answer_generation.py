import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# LLM instance
model = init_chat_model(
    model="google_genai:gemini-2.5-flash-lite",
    model_provider="gemini",
    temperature=0.1,
    api_key=os.getenv("GOOGLE_API_KEY"),
    max_tokens=200,
    max_retries=1,
)

# chat History
conversion = []


# TODO: Call LLM and pass the query and retrieved docs to answer the query

def start_chat():
    print("Starting chat with LLM...")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        response = model.invoke([user_input, conversion])
        conversion.append((user_input, response.content))
        print("LLM: ", response.content)
        

if __name__ == "__main__":
    start_chat()
