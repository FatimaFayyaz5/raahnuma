import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title='🧭 Raahnuma — Legal Document Assistant', layout='wide')

st.title("🧭 Raahnuma — راہنما")
st.subheader("Justice shouldn't be a privilege.")

# Sidebar
with st.sidebar:
    st.header("Document Management")
    uploaded_file = st.file_uploader("Upload Legal Document", type=['pdf', 'docx', 'txt'])
    
    if uploaded_file is not None:
        if st.button("Process Document"):
            with st.spinner("Processing..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                res = requests.post(f"{API_URL}/upload", files=files)
                if res.status_code == 200:
                    st.success("Document uploaded and processed successfully!")
                else:
                    st.error(f"Error: {res.text}")
                    
    st.divider()
    st.subheader("Uploaded Documents")
    try:
        docs_res = requests.get(f"{API_URL}/documents")
        if docs_res.status_code == 200:
            docs = docs_res.json()
            for doc in docs:
                st.write(f"📄 {doc['source']}")
        else:
            st.write("Could not fetch documents.")
    except Exception as e:
        st.write("API not running.")

# Main area tabs
tab1, tab2 = st.tabs(["💬 Q&A", "📄 Document Viewer"])

with tab1:
    st.markdown("### Ask questions about your legal documents")
    
    query = st.text_input("Enter your question:")
    use_llm = st.checkbox("Try generative model (Experimental)", value=False)
    
    if st.button("Ask"):
        if query:
            with st.spinner("Searching for answers..."):
                try:
                    payload = {"query": query, "top_k": 5, "use_llm": use_llm}
                    res = requests.post(f"{API_URL}/ask", json=payload)
                    
                    if res.status_code == 200:
                        data = res.json()
                        
                        # Answer card
                        st.markdown("### Answer")
                        st.info(data["answer"])
                        
                        # Metrics row
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Confidence Score", f"{data['confidence']:.2f}")
                        with col2:
                            ver_status = data['verification']['status']
                            st.markdown(f"**Verification:** {ver_status}")
                            st.caption(data['verification']['reason'])
                            
                        # Citations
                        st.markdown("### Sources")
                        for citation in data["citations"]:
                            with st.expander(f"Source [{citation['id']}]: {citation['source']} (Relevance: {citation['score']:.2f})"):
                                st.write(citation['text'])
                    else:
                        st.error("Failed to get answer.")
                except Exception as e:
                    st.error(f"Failed to connect to API. Is it running? Error: {e}")

with tab2:
    st.markdown("### Document Viewer")
    try:
        docs_res = requests.get(f"{API_URL}/documents")
        if docs_res.status_code == 200:
            docs = docs_res.json()
            if docs:
                selected_doc = st.selectbox("Select document to view", [d['source'] for d in docs])
                if selected_doc:
                    chunks_res = requests.get(f"{API_URL}/chunks/{selected_doc}")
                    if chunks_res.status_code == 200:
                        chunks = chunks_res.json()
                        # Reconstruct basic text
                        full_text = "\n\n".join([f"--- Page {c['page']}, Chunk {c['chunk_index']} ---\n{c['text']}" for c in chunks])
                        st.text_area("Document Text", full_text, height=600)
            else:
                st.info("No documents uploaded yet.")
    except Exception:
         st.info("API not running.")
