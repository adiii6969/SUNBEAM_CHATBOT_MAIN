
import streamlit as st
from chatbot import generate_answer

# Page configuration
st.set_page_config(
    page_title="Sunbeam Enquiry Assistant",
    page_icon="🎓",
    layout="centered"
)

# Application heading
st.title("🎓 Sunbeam Enquiry Assistant")

st.write(
    "Ask questions about Sunbeam internship programs, "
    "courses, technologies and training."
)

# Store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Retrieved Sources"):
                for i, source in enumerate(message["sources"]):
                    st.write(
                        f"{i+1}. "
                        f"{source.get('internship', 'Unknown')} - "
                        f"{source.get('file_name', 'Unknown')}"
                    )

# Accept user question
question = st.chat_input("Ask your Sunbeam enquiry...")

if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Searching Sunbeam information..."):

            try:
                answer, sources = generate_answer(question)

                st.markdown(answer)

                with st.expander("Retrieved Sources"):
                    for i, source in enumerate(sources):
                        st.write(
                            f"{i+1}. "
                            f"{source.get('internship', 'Unknown')} - "
                            f"{source.get('file_name', 'Unknown')}"
                        )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"An error occurred: {e}")
