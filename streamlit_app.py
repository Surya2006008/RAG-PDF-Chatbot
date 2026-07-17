import os
import hashlib

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

# -------------------------
# Load Environment
# -------------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key
)

# -------------------------
# Streamlit Setup
# -------------------------
st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RAG PDF Chatbot")

# -------------------------
# Session State
# -------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_pdf_hash" not in st.session_state:
    st.session_state.current_pdf_hash = None

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

if "page_count" not in st.session_state:
    st.session_state.page_count = 0

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
# -------------------------
# Upload PDF
# -------------------------
uploaded_file = st.sidebar.file_uploader(
    "Choose a PDF",
    type="pdf"
)
st.sidebar.divider()

st.sidebar.subheader("📊 PDF Information")

if st.session_state.pdf_name:
    st.sidebar.write(f"**PDF:** {st.session_state.pdf_name}")
    st.sidebar.write(f"**Pages:** {st.session_state.page_count}")
    st.sidebar.write(f"**Chunks:** {st.session_state.chunk_count}")
    st.sidebar.write("**Embeddings:** all-MiniLM-L6-v2")
    st.sidebar.write("**LLM:** Gemini 2.5 Flash")
    st.sidebar.success("✅ Ready")
else:
    st.sidebar.info("Upload a PDF to begin.")

if uploaded_file :

    os.makedirs("data", exist_ok=True)
    pdf_path = os.path.join("data", uploaded_file.name)

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("✅ PDF uploaded!")
    # Create a unique ID for this PDF
    pdf_hash = hashlib.md5(uploaded_file.getbuffer()).hexdigest()
    if st.session_state.current_pdf_hash == pdf_hash:
        st.info("📄 This PDF is already loaded.")
    else:
        st.session_state.vector_store = None
        st.session_state.current_pdf_hash = pdf_hash

# Folder where the FAISS index for this PDF will be stored
    index_path = os.path.join("faiss_indexes", pdf_hash)

    os.makedirs("faiss_indexes", exist_ok=True)

    try:
        with st.spinner("📄 Processing PDF..."):
        # Check if we already processed this PDF
            if os.path.exists(index_path):

                st.info("⚡ Loading existing vector database...")

                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )

                st.session_state.vector_store = FAISS.load_local(
                    index_path,
                    embeddings,
                    allow_dangerous_deserialization=True
                )

                st.success("✅ Vector database loaded!")

            else:
                loader = PyPDFLoader(pdf_path)
                documents = loader.load()

                full_text = "\n".join(doc.page_content for doc in documents)

                if not full_text.strip():
                    st.error("❌ This PDF contains no selectable text.")
                    st.stop()

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=100
                )

                chunks = splitter.split_documents(documents)

                if len(chunks) == 0:
                    st.error("❌ No chunks created.")
                    st.stop()

                st.session_state.pdf_name = uploaded_file.name
                st.session_state.page_count = len(documents)
                st.session_state.chunk_count = len(chunks)    

                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )

                vector_store = FAISS.from_documents(
                    chunks,
                    embeddings
                )

            # Save the vector database
                vector_store.save_local(index_path)

                st.session_state.vector_store = vector_store

                st.success("✅ Vector database created and saved!")

    except Exception as e:
        st.error(f"Embedding error: {e}")
        st.stop()

# -------------------------
# Ask Question
# -------------------------
st.divider()
st.subheader("Ask a question")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your PDF")

if question:

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    if st.session_state.vector_store is None:
        st.warning("Please upload a PDF first.")
        st.stop()

    history_text = "\n".join(
    f"{m['role']}: {m['content']}"
    for m in st.session_state.messages  
    )

    retriever = st.session_state.vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 20
    }
)

    results = retriever.invoke(question)
    pages = sorted(set(doc.metadata["page"] + 1 for doc in results))

    context = "\n\n".join(
        doc.page_content for doc in results
    )

    prompt = f"""
You are a helpful AI assistant that answers questions only from the uploaded PDF.

Conversation History:
{history_text}

Context from PDF:
{context}

Current User Question:
{question}

Instructions:
- Use the retrieved PDF context as the primary source.
- Use the conversation history only to resolve references like "he", "it", "the second one", or follow-up questions.
- Never invent information that is not present in the retrieved PDF context.
- If the answer cannot be found in the retrieved context, reply exactly:
I couldn't find that information in the PDF.
"""

    with st.spinner("🤖 Thinking..."):
        response = llm.invoke(prompt)

    with st.chat_message("assistant"):

        st.markdown(response.content)

        st.caption("📚 Source Pages: " + ", ".join(map(str, pages)))

        with st.expander("📖 View Retrieved Context"):

            for i, doc in enumerate(results, start=1):

                st.markdown(f"### Chunk {i}")

                st.markdown(f"**Page {doc.metadata['page'] + 1}**")

                st.write(doc.page_content)

                st.divider()

    st.session_state.messages.append(
        {"role": "assistant", "content": response.content}
    )