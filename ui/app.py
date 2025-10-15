import streamlit as st, requests

st.set_page_config(page_title="Knowledge-base RAG", layout="wide")
API = st.secrets.get("API", "http://localhost:8000")

st.title("📚 Knowledge-base Search (RAG)")

with st.sidebar:
    st.header("Ingestion")
    files = st.file_uploader("Upload PDFs/TXT", type=["pdf","txt","md"], accept_multiple_files=True)
    if st.button("Upload & Ingest", use_container_width=True):
        if not files:
            st.warning("Please choose at least one file.")
        else:
            up_files = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in files]
            r1 = requests.post(f"{API}/upload", files=up_files).json()
            r2 = requests.post(f"{API}/ingest").json()
            st.success(f"Uploaded: {r1.get('uploaded')}. Ingested docs={r2.get('docs')}, chunks={r2.get('chunks')}")

st.subheader("Ask a question from your documents")
q = st.text_input("Your question", placeholder="e.g., Summarize section on risk management from the policy PDF")
k = st.slider("Top-K passages", 1, 12, 6)

if st.button("Search", type="primary"):
    if not q.strip():
        st.warning("Type a question first.")
    else:
        res = requests.post(f"{API}/query", json={"query": q, "k": k}).json()
        st.markdown("### Answer")
        st.write(res.get("answer", "(no answer)"))

        st.markdown("### Citations")
        for c in res.get("citations", []):
            st.code(c)

        with st.expander("Retrieved Context", expanded=False):
            for h in res.get("contexts", []):
                st.markdown(f"**Source:** {h['source']} — chunk {h['chunk_id']} — score {h.get('score',0):.3f}")
                st.write(h['text'])
