import os
import asyncio
import warnings
import streamlit as st

try:
    asyncio.get_running_loop()
except RuntimeError:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
# importing modules

import os
import warnings
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain

warnings.filterwarnings("ignore")

# STREAMLIT UI

st.set_page_config(page_title="AI Share Market Analysis")

st.title("AI Share Market Analysis")
st.write("Upload the PDF and ask questions")

# GOOGLE API KEY

api_key = st.text_input("Enter Gemini API Key", type="password")

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

# Upload PDF

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file is not None:

    # Save uploaded PDF temporarily

    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF Uploaded Successfully")

    # Load PDF

    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Split text into chunks

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    text = text_splitter.split_documents(documents)

    st.write(f"Total Chunks Created: {len(text)}")

    # Embedding model

    embeddings_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create or Load FAISS index

    if os.path.exists("Faiss_index"):

        Vector_db = FAISS.load_local(
            "Faiss_index",
            embeddings_model,
            allow_dangerous_deserialization=True
        )

        st.success("FAISS Index Loaded Successfully")

    else:

        Vector_db = FAISS.from_documents(text, embeddings_model)

        Vector_db.save_local("Faiss_index")

        st.success("FAISS Vector Database Created")

    # User Question

    query = st.text_input("Ask Question From PDF")

    if query:

        # Similarity Search

        docs = Vector_db.similarity_search(query, k=3)

        # Gemini Model

        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0
        )

        # QA Chain

        chain = load_qa_chain(llm, chain_type="stuff")

        # Response

        response = chain.run(
            input_documents=docs,
            question=query
        )

        st.subheader("AI Response")
        st.write(response)
