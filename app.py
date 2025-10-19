# app.py
import os, time
import streamlit as st
from dotenv import load_dotenv
from rag_pipeline import answer_query

load_dotenv()
st.set_page_config(page_title="AI Research Assistant", layout="wide")
st.title("🔎 AI Research Assistant — RAG + Agent")

mode = st.radio("Mode", ["MVP RAG", "Agent"], horizontal=True)
query = st.text_input("Ask a research question", placeholder="e.g., What are key drivers of lake surface warming in winter?")
k = st.slider("Top-K", 3, 12, 6)

if st.button("Run") and query.strip():
    start = time.time()
    with st.spinner("Thinking..."):
        if mode == "MVP RAG":
            ans, docs = answer_query(query, k=k)
            st.markdown("### Answer")
            st.write(ans)
            with st.expander("Retrieved context"):
                for i, d in enumerate(docs, 1):
                    st.markdown(f"**[{i}]** {d.metadata.get('source','?')}")
                    st.write(d.page_content[:1000] + "...")
        else:
            final, draft = agent_ask(query)
            st.markdown("### Agent Answer")
            st.write(final)
    st.caption(f"Latency: {time.time() - start:.2f}s")
