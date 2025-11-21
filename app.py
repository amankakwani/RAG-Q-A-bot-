import streamlit as st
import rag_engine

st.set_page_config(page_title="RAG with Gemini", layout="wide")

st.title("🤖 Chat with your Documents (RAG)")

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Enter Google API Key", type="password")
    st.markdown("[Get your API Key here](https://aistudio.google.com/app/apikey)")
    
    st.header("Upload Documents")
    uploaded_files = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True)
    
    process_button = st.button("Process Documents")

# Initialize session state
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Processing Logic
if process_button and uploaded_files and api_key:
    with st.spinner("Processing documents..."):
        try:
            docs = rag_engine.load_documents(uploaded_files)
            vectorstore = rag_engine.create_vector_store(docs, api_key)
            st.session_state.rag_chain = rag_engine.get_rag_chain(vectorstore, api_key)
            st.success("Documents processed successfully! You can now ask questions.")
        except Exception as e:
            st.error(f"Error processing documents: {e}")
elif process_button and not api_key:
    st.warning("Please enter a Google API Key.")

# Chat Interface
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your documents"):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    if st.session_state.rag_chain:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.rag_chain.invoke({"input": prompt})
                    answer = response["answer"]
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"Error generating response: {e}")
    else:
        with st.chat_message("assistant"):
            st.warning("Please upload and process documents first.")
