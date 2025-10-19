# app.py
import os
import html
import streamlit as st
from dotenv import load_dotenv
from rag_pipeline import answer_query, load_index

# Import your agent function
from agent_module import agent_ask

# Load environment variables
load_dotenv()

# ==========================================================
# STREAMLIT APP CONFIG
# ==========================================================
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 AI Research Assistant")
st.caption("LangChain RAG + Agent powered by OpenAI and Chroma")

# Sidebar options
mode = st.sidebar.radio("Select Mode", ["RAG", "Agent"], index=0)
st.sidebar.markdown("---")
st.sidebar.markdown("💡 **RAG:** Retrieves answers from indexed documents.\n\n"
                    "🤖 **Agent:** Uses reasoning + context for multi-step thinking.")

# ==========================================================
# SETUP
# ==========================================================
# Ensure index exists
try:
    vectorstore = load_index()
except Exception as e:
    st.error(f"⚠️ Could not load index: {e}")
    st.stop()

# Maintain chat state
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# ==========================================================
# CHAT UI
# ==========================================================
user_input = st.chat_input("Ask me anything about your indexed documents...")

if user_input:
    st.session_state["messages"].append({"role": "user", "content": user_input})

# Display chat history
for msg in st.session_state["messages"]:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            # sanitize output to fix Markdown regex bug
            safe_content = html.escape(msg["content"])
            st.markdown(safe_content, unsafe_allow_html=True)

# ==========================================================
# RESPONSE HANDLER
# ==========================================================
if user_input:
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                if mode == "RAG":
                    answer, _ = answer_query(user_input)
                else:
                    answer = agent_ask(user_input)
            except Exception as e:
                answer = f"❌ Error: {e}"

            # sanitize + display
            safe_answer = html.escape(answer)
            st.markdown(safe_answer, unsafe_allow_html=True)

    st.session_state["messages"].append({"role": "assistant", "content": answer})
