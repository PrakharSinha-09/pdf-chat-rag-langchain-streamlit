import os
import streamlit as st
from rag_utility import process_document, answer_question

# load current working directory
working_dir = os.path.dirname(os.path.abspath(__file__))

# streamlit page setup
st.set_page_config(page_title=" PDF QA ChatBot", page_icon="📄🤖", layout="centered")

st.title("📄💬 PDF QA Chatbot")

# file uploader for PDF documents
uploaded_files = st.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    saved_files = []
    for uploaded_file in uploaded_files:
        save_path = os.path.join(working_dir, uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        saved_files.append(uploaded_file.name)
    st.success(f"{len(saved_files)} file(s) uploaded successfully!")

    # process the uploaded documents to create vectorstore
    process_document(saved_files)
    st.success("Documents processed and vectorstore created!")

# input box for user question
user_question = st.text_input("Ask a question about the uploaded PDF document:")

if st.button("Answer"):          #if button is clicked, then run the below lines of code.
    answer = answer_question(user_question)
    st.markdown(f"**Answer:** {answer}")




    
