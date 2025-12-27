import os
from dotenv import load_dotenv

from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA

# load environment variables from .env file
load_dotenv()

working_dir = os.path.dirname(os.path.abspath(__file__))   # get current working directory, of this script file so that when user upload a file, we can save it in this directory.. we can concatenate the abosolute path of this directory with the filename user uploads.

# load the embedding model for retrieval
embedding_model = HuggingFaceEmbeddings()

# initializing the GROQ model
model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.0
)

# document ingestion process
def process_document(file_names):
    all_documents = []
    for file_name in file_names:
        # loading the document
        loader = UnstructuredPDFLoader(f"{working_dir}/{file_name}")
        document = loader.load()
        all_documents.extend(document)

    # initializing the text splitter to split document into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    texts_chunks = text_splitter.split_documents(all_documents)

    #storing the vector embeddings of the document chunks in Chroma vectorstore
    vectorstore = Chroma.from_documents(
        documents=texts_chunks,
        embedding=embedding_model,
        persist_directory=f"{working_dir}/vectorstore",
        collection_name="pdf_docs"
    )

    return 0

# building the retrieval-based QA system
def answer_question(user_question):
    #load the persistent vectorstore
    vectorstore = Chroma(
        persist_directory=f"{working_dir}/vectorstore",
        collection_name="pdf_docs",
        embedding_function=embedding_model
    )

    # creating the retriever from the vectorstore, which will retrieve relevant document chunks based on similarity to the user question
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})  # retrieving top 3 similar documents

    # building the retrieval-based QA system using RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=model,
        chain_type="stuff",   # stuffing all retrieved documents into the prompt
        retriever=retriever,
    )

    response = qa_chain.invoke({"query": user_question})     # this query gets converted into a vector embedding using the embedding model and then compared with the embeddings in the vectorstore using similarity search to retrieve relevant documents... then these documents along with the USER query is sent to the LLM, which we then say as Prompt to generate the answer.
    return response["result"]