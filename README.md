# 🎓 Machine Learning Textbook RAG Tutor

A local-first, textbook-grounded **Retrieval-Augmented Generation (RAG)** chatbot built with **LangChain**, **ChromaDB**, **local ONNX embeddings**, **Groq LLM**, and a custom-themed **Streamlit** interface.

Designed to act as a beginner-friendly Machine Learning tutor, the assistant answers strictly from a 348-page Machine Learning textbook, renders mathematical formulas cleanly in LaTeX, cites exact PDF page numbers, and refuses out-of-scope questions to prevent hallucinations.

---

## ✨ Key Features

* **Local-First Embeddings (ONNX):** Runs `all-MiniLM-L6-v2` locally via ONNX Runtime (`MiniLMONNXEmbeddings`) with zero external embedding API costs or data leakage.
* **MMR Semantic Retrieval:** Uses ChromaDB with **Maximal Marginal Relevance (MMR)** (`fetch_k=12`, `k=4`, `lambda_mult=0.7`) across 1,166 indexed textbook chunks to balance relevance and passage diversity.
* **Verifiable PDF Page Citations:** Extracts page numbers directly from ChromaDB chunk metadata (never LLM-guessed) and displays collapsible textbook excerpts under every answer.
* **Zero-Hallucination Guardrail:** Enforces strict system-prompt grounding; out-of-textbook questions return a clean refusal with no fabricated citations.
* **Math-Ready Custom UI:** Midnight-Indigo Streamlit interface featuring starter prompt cards, pill-style citation badges, and automatic LaTeX normalization (`$...$` and `$$...$$`).
* **Production Safeguards:** Startup checks for API keys and vector store integrity, empty-input filtering, and retry/error handling around Groq API calls.

---

## 🏗️ System Architecture

```text
User Question (Streamlit UI)
        │
        ▼
Input Validation & ask_tutor()  [src/rag_chain.py]
        │
        ▼
Local ONNX Embeddings (all-MiniLM-L6-v2)
        │
        ▼
ChromaDB Vector Store (1,166 chunks · MMR Search: fetch_k=12 → k=4)
        │
        ├──► Retrieved Textbook Context ──► Grounded RAG Prompt ──► Groq LLM (openai/gpt-oss-120b)
        │                                                                   │
        └──► Chunk Metadata (PDF Pages & Excerpts) ─────────────────────────┴──► Verified Answer + Page Pills
```

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **LLM Inference** | Groq (`openai/gpt-oss-120b`, `temperature=0`) via `langchain-groq` |
| **Embeddings** | Local ONNX (`all-MiniLM-L6-v2`) via `onnxruntime` & `tokenizers` |
| **Vector Database** | ChromaDB (`langchain-chroma`, persisted locally in `chroma_db/`) |
| **Orchestration** | LangChain (`langchain-core`, LCEL) |
| **Frontend UI** | Streamlit + custom theme (`.streamlit/config.toml`) & CSS |
| **Configuration** | `python-dotenv` (`.env` excluded via `.gitignore`) |

---

## 📁 Project Structure

```text
ML_RAG_Chatbot/
├── .streamlit/
│   └── config.toml          # Custom Midnight-Indigo dark theme
├── src/
│   ├── load.py              # PDF document loader (PyPDFLoader)
│   ├── chunk.py             # Text splitting into overlapping textbook chunks
│   ├── tokenizer_test.py    # Local Hugging Face tokenizer verification
│   ├── embedding_test.py    # Custom MiniLMONNXEmbeddings class
│   ├── vector_store.py      # ChromaDB collection creation & similarity test
│   ├── groq_test.py         # Groq API key and LangChain LLM connection test
│   └── rag_chain.py         # End-to-end MMR RAG chain, guardrails & citations
├── app.py                   # Streamlit chat interface
├── .gitignore               # Excludes .env, .venv/, Data/, models/, chroma_db/
├── requirements.txt         # Python dependencies
└── README.md
```

> **Note on excluded assets:** The source PDF (`Data/`), local ONNX model weights (`models/`), persisted ChromaDB index (`chroma_db/`), virtual environment (`.venv/`), and API keys (`.env`) are intentionally excluded via `.gitignore` to keep the repository lightweight and secure.

---

## 🚀 Setup & Installation

### 1. Clone the repository
```cmd
git clone [https://github.com/mohitkumarsharma1194-gec/ML_RAG_Chatbot.git](https://github.com/mohitkumarsharma1194-gec/ML_RAG_Chatbot.git)
cd ML_RAG_Chatbot
```

### 2. Create and activate a virtual environment (Windows `cmd`)
```cmd
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies
```cmd
pip install -r requirements.txt
```

### 4. Configure environment variables
Create a `.env` file in the project root and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

# 🎓 Machine Learning Textbook RAG Tutor

A local-first, textbook-grounded **Retrieval-Augmented Generation (RAG)** chatbot built with **LangChain**, **ChromaDB**, **local ONNX embeddings**, **Groq LLM**, and a custom-themed **Streamlit** interface.

Designed to act as a beginner-friendly Machine Learning tutor, the assistant answers strictly from a 348-page Machine Learning textbook, renders mathematical formulas cleanly in LaTeX, cites exact PDF page numbers, and refuses out-of-scope questions to prevent hallucinations.

---

## ✨ Key Features

* **Local-First Embeddings (ONNX):** Runs `all-MiniLM-L6-v2` locally via ONNX Runtime (`MiniLMONNXEmbeddings`) with zero external embedding API costs or data leakage.
* **MMR Semantic Retrieval:** Uses ChromaDB with **Maximal Marginal Relevance (MMR)** (`fetch_k=12`, `k=4`, `lambda_mult=0.7`) across 1,166 indexed textbook chunks to balance relevance and passage diversity.
* **Verifiable PDF Page Citations:** Extracts page numbers directly from ChromaDB chunk metadata (never LLM-guessed) and displays collapsible textbook excerpts under every answer.
* **Zero-Hallucination Guardrail:** Enforces strict system-prompt grounding; out-of-textbook questions return a clean refusal with no fabricated citations.
* **Math-Ready Custom UI:** Midnight-Indigo Streamlit interface featuring starter prompt cards, pill-style citation badges, and automatic LaTeX normalization (`$...$` and `$$...$$`).
* **Production Safeguards:** Startup checks for API keys and vector store integrity, empty-input filtering, and retry/error handling around Groq API calls.

---

## 🏗️ System Architecture

```text
User Question (Streamlit UI)
        │
        ▼
Input Validation & ask_tutor()  [src/rag_chain.py]
        │
        ▼
Local ONNX Embeddings (all-MiniLM-L6-v2)
        │
        ▼
ChromaDB Vector Store (1,166 chunks · MMR Search: fetch_k=12 → k=4)
        │
        ├──► Retrieved Textbook Context ──► Grounded RAG Prompt ──► Groq LLM (openai/gpt-oss-120b)
        │                                                                   │
        └──► Chunk Metadata (PDF Pages & Excerpts) ─────────────────────────┴──► Verified Answer + Page Pills
```

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **LLM Inference** | Groq (`openai/gpt-oss-120b`, `temperature=0`) via `langchain-groq` |
| **Embeddings** | Local ONNX (`all-MiniLM-L6-v2`) via `onnxruntime` & `tokenizers` |
| **Vector Database** | ChromaDB (`langchain-chroma`, persisted locally in `chroma_db/`) |
| **Orchestration** | LangChain (`langchain-core`, LCEL) |
| **Frontend UI** | Streamlit + custom theme (`.streamlit/config.toml`) & CSS |
| **Configuration** | `python-dotenv` (`.env` excluded via `.gitignore`) |

---

## 📁 Project Structure

```text
ML_RAG_Chatbot/
├── .streamlit/
│   └── config.toml          # Custom Midnight-Indigo dark theme
├── src/
│   ├── load.py              # PDF document loader (PyPDFLoader)
│   ├── chunk.py             # Text splitting into overlapping textbook chunks
│   ├── tokenizer_test.py    # Local Hugging Face tokenizer verification
│   ├── embedding_test.py    # Custom MiniLMONNXEmbeddings class
│   ├── vector_store.py      # ChromaDB collection creation & similarity test
│   ├── groq_test.py         # Groq API key and LangChain LLM connection test
│   └── rag_chain.py         # End-to-end MMR RAG chain, guardrails & citations
├── app.py                   # Streamlit chat interface
├── .gitignore               # Excludes .env, .venv/, Data/, models/, chroma_db/
├── requirements.txt         # Python dependencies
└── README.md
```

> **Note on excluded assets:** The source PDF (`Data/`), local ONNX model weights (`models/`), persisted ChromaDB index (`chroma_db/`), virtual environment (`.venv/`), and API keys (`.env`) are intentionally excluded via `.gitignore` to keep the repository lightweight and secure.

---

## 🚀 Setup & Installation

### 1. Clone the repository
```cmd
git clone [https://github.com/mohitkumarsharma1194-gec/ML_RAG_Chatbot.git](https://github.com/mohitkumarsharma1194-gec/ML_RAG_Chatbot.git)
cd ML_RAG_Chatbot
```

### 2. Create and activate a virtual environment (Windows `cmd`)
```cmd
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies
```cmd
pip install -r requirements.txt
```

### 4. Configure environment variables
Create a `.env` file in the project root and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 5. Prepare local assets & build the vector database
1. Place the Machine Learning textbook PDF in `Data/` and the `all-MiniLM-L6-v2` ONNX model files in `models/`.
2. Run the ingestion/vector store script to populate `chroma_db/`:
   ```cmd
   python src/vector_store.py
   ```
3. *(Optional)* Verify the backend RAG pipeline and guardrails from the terminal:
   ```cmd
   python src/rag_chain.py
   ```

### 6. Launch the Streamlit Chatbot
```cmd
python -m streamlit run app.py
```
> **Windows Tip:** Running via `python -m streamlit run app.py` executes Streamlit through the signed Python interpreter and avoids Windows Device Guard / Smart App Control blocks on `.venv\Scripts\streamlit.exe`.

---

## 🧪 Example Behavior

* **In-textbook query:** *"What is the bias-variance tradeoff?"*
  * Returns a structured explanation with rendered LaTeX equations ($\bar E_{\text{new}} = \text{Irreducible error} + \text{Bias}^2 + \text{Variance}$), a comparison table, cited **PDF pages (89, 91, 93)**, and 4 expandable textbook excerpts.
* **Out-of-textbook query:** *"Who won the 2022 FIFA World Cup?"*
  * Refuses cleanly: *"I could not find the answer to this question in the provided textbook excerpts."* with no page citations shown.

---

## 👤 Author

**Mohit Sharma**  
GitHub: [@mohitkumarsharma1194-gec](https://github.com/mohitkumarsharma1194-gec)