# 📄 RAG PDF Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Python, Streamlit, LangChain, FAISS, Hugging Face embeddings, and Google Gemini.

## 🚀 Features

- Upload PDF documents
- Semantic search using FAISS
- Ask questions about uploaded PDFs
- Multi-turn conversational memory
- Source page references
- Retrieved context viewer
- Persistent FAISS indexes for faster reloads
- Local Hugging Face embeddings
- Google Gemini 2.5 Flash for answer generation

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- FAISS
- Hugging Face Sentence Transformers
- Google Gemini API

## 📂 Project Structure

```
RAG-PDF-Chatbot/
│── streamlit_app.py
│── requirements.txt
│── README.md
│── .env.example
│── data/
│── faiss_indexes/
```

## ⚙️ Installation

1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/RAG-PDF-Chatbot.git
```

2. Move into the project

```bash
cd RAG-PDF-Chatbot
```

3. Create a virtual environment

```bash
python -m venv venv
```

4. Activate it

Windows:

```bash
venv\Scripts\activate
```

5. Install dependencies

```bash
pip install -r requirements.txt
```

6. Create a `.env` file

```env
GEMINI_API_KEY=YOUR_API_KEY
```

7. Run the application

```bash
streamlit run streamlit_app.py
```

## 📸 Screenshots

(Add screenshots after deployment.)

## 👨‍💻 Author

Surya