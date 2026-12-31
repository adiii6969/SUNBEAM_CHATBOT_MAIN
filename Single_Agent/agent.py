
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware

from Single_Agent.tools import retrieve_information

load_dotenv()

# Step 1: System Prompt

SYSTEM_PROMPT = """
You are a helpful Sunbeam Institute assistant.

Responsibilities:

1. Answer questions about Sunbeam courses,
   internships, admissions and training programmes.

2. Use retrieve_information whenever the user
   asks about Sunbeam-related information.

3. For general questions unrelated to Sunbeam,
   answer directly using general knowledge.

4. Never invent Sunbeam-related information.

5. If retrieved information does not contain
   the answer, clearly communicate that.

6. Give accurate and concise answers.
"""

# Step 2: Primary Model

primary_model = init_chat_model(
    "groq:openai/gpt-oss-20b",
    temperature=0
)

# Step 3: Fallback Models

fallback_middleware = ModelFallbackMiddleware(
    "google_genai:gemini-2.5-flash",
    "ollama:qwen2.5:3b"
)

# Step 4: Create Agent

agent = create_agent(
    model=primary_model,
    tools=[retrieve_information],
    system_prompt=SYSTEM_PROMPT,
    middleware=[fallback_middleware]
)

# Step 5: Get Agent

def get_agent():
    return agent

# Step 6: Ask Question

def ask_agent(question: str, chat_history=None):

    messages = list(chat_history or [])

    messages.append({
        "role": "user",
        "content": question
    })

    response = agent.invoke({
        "messages": messages
    })

    return response["messages"][-1].content


# Step 7: CLI Testing

if __name__ == "__main__":

    print("=======================================")
    print("       SUNBEAM SINGLE AGENT CHATBOT")
    print("=======================================")

    while True:

        question = input("\nYou: ")

        if question.lower() in ["exit", "quit"]:
            print("Chatbot stopped.")
            break

        try:
            answer = ask_agent(question)
            print("\nAssistant:", answer)

        except Exception as error:
            print("\nError:", error)
