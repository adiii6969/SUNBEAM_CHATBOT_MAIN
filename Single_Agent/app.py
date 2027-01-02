# IMPLEMENTATION OF SINGLE AGENT - app.py 
import streamlit as st
from agent import ask_agent

st.set_page_config(
    page_title="Sunbeam Single Agent Chatbot",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Sunbeam Internship Enquiry Chatbot")
st.caption("Single-Agent Architecture")
st.write("Ask questions about Sunbeam courses, internships, admissions and training programmes.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
question = st.chat_input("Ask your question...")

if question:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                answer = ask_agent(
                    question,
                    chat_history=st.session_state.messages[:-1]
                )

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:
                st.error(f"Error: {error}")
