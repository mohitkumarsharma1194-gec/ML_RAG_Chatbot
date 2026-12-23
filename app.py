import streamlit as st

st.set_page_config(
    page_title="ML Textbook RAG Tutor",
    page_icon="📘",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading ML Tutor engine (ONNX embeddings & ChromaDB)...")
def load_tutor():
    from src.rag_chain import ask_tutor
    return ask_tutor


def render_sources(pages: list[int], excerpts: list[dict]) -> None:
    if not pages:
        return
    page_list = ", ".join(str(p) for p in pages)
    st.caption(f"📖 Sources: Machine Learning Textbook (PDF pages: {page_list})")

    if excerpts:
        with st.expander(f"View retrieved textbook excerpts ({len(excerpts)} chunks)"):
            for idx, item in enumerate(excerpts, start=1):
                page_label = f"Page {item['page']}" if item.get("page") else "Unknown page"
                st.markdown(f"**Excerpt {idx} ({page_label})**")
                st.write(item["content"])
                if idx < len(excerpts):
                    st.divider()


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! I am your **Machine Learning Textbook Tutor**. "
                "Ask me any concept from the textbook and I will explain it clearly "
                "with exact PDF page citations."
            ),
            "pages": [],
            "excerpts": [],
        }
    ]

# Sidebar with tech stack info, sample questions, and reset button
selected_prompt = None
with st.sidebar:
    st.header("📘 ML RAG Tutor")
    st.markdown(
        "Answers are grounded strictly in the 348-page Machine Learning textbook "
        "to prevent hallucinations."
    )

    st.subheader("Try a sample question")
    sample_questions = [
        "What is supervised learning?",
        "Explain the bias-variance tradeoff.",
        "How does k-nearest neighbors work?",
        "What causes overfitting?",
    ]
    for q in sample_questions:
        if st.button(q, width="stretch"):
            selected_prompt = q

    st.divider()
    if st.button("Clear Chat History", type="secondary", width="stretch"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        "**Stack:** Local ONNX (`all-MiniLM-L6-v2`) · ChromaDB (MMR) · "
        "Groq (`openai/gpt-oss-120b`) · LangChain · Streamlit"
    )

# Main header
st.title("📘 Machine Learning Tutor")
st.caption("Ask questions directly from your ML textbook with verified page citations.")

# Load cached RAG engine once at startup
try:
    ask_tutor = load_tutor()
except Exception as exc:
    st.error(f"Failed to initialize the RAG Tutor engine: {exc}")
    st.stop()

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("pages", []), message.get("excerpts", []))

# Accept user input from either the bottom chat box or a sidebar sample button
typed_prompt = st.chat_input("Ask a question from the Machine Learning textbook...")
user_prompt = selected_prompt or typed_prompt

if user_prompt:
    # 1. Show and save the user's question
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # 2. Retrieve textbook chunks and generate the tutor response
    with st.chat_message("assistant"):
        with st.spinner("Searching textbook and preparing explanation..."):
            result = ask_tutor(user_prompt)

        st.markdown(result["answer"])
        render_sources(result.get("pages", []), result.get("excerpts", []))

    # 3. Save the assistant response with its page citations and excerpts
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "pages": result.get("pages", []),
            "excerpts": result.get("excerpts", []),
        }
    )