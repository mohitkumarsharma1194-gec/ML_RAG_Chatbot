from dotenv import load_dotenv
from langchain_groq import ChatGroq

# 1. Load GROQ_API_KEY from the root .env file into environment memory
load_dotenv()

# 2. Connect to Groq's LLM through LangChain
# ChatGroq automatically looks for the GROQ_API_KEY environment variable
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# 3. Send a quick test question to confirm the live API connection works
question = "In two simple sentences, what is supervised learning?"
print(f"Sending question to Groq: {question}\n")

response = llm.invoke(question)

print("Groq LLM Response:")
print(response.content)