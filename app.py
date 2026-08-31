import streamlit as st
from pypdf import PdfReader
from google import genai
import re
import numpy as np
import faiss


# ---------------- CONFIGURATION ----------------

try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    st.error("Please configure GEMINI_API_KEY in .streamlit/secrets.toml")
    st.stop()

client = genai.Client(api_key=api_key)


# ---------------- CHUNKING ----------------

def create_chunks(text, chunk_size=500, overlap=100):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk.strip())

        start += chunk_size - overlap

    return chunks


# ---------------- EMBEDDINGS ----------------

def create_embeddings(texts):
    embeddings = []

    batch_size = 20

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch
        )

        for embedding in response.embeddings:
            embeddings.append(embedding.values)

    return np.array(embeddings, dtype="float32")


# ---------------- FAISS INDEX ----------------

def create_faiss_index(embeddings):

    # Normalize vectors so inner product becomes
    # equivalent to cosine similarity
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# ---------------- RETRIEVAL ----------------

def retrieve_chunks(question, chunks, index, top_k=3):

    question_embedding = create_embeddings([question])

    faiss.normalize_L2(question_embedding)

    scores, indices = index.search(question_embedding, top_k)

    retrieved_chunks = []

    for score, i in zip(scores[0], indices[0]):
       if i != -1:
        retrieved_chunks.append((chunks[i], float(score)))

    return retrieved_chunks
    

# ---------------- GEMINI GENERATION ----------------

def generate_answer(question, retrieved_chunks):

    context = "\n\n".join(
    chunk for chunk, score in retrieved_chunks
)

    prompt = f"""
You are an AI career assistant.

Answer the user's question using ONLY the provided context.

If the answer is not present in the context, say:
"I could not find this information in the document."

Context:
{context}

User Question:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt
    )

    return response.text


# ---------------- STREAMLIT UI ----------------

st.title("AI Placement Assistant")

uploaded_file = st.file_uploader(
    "Upload a Job Description PDF",
    type=["pdf"]
)


if uploaded_file:

    # -------- PDF TEXT EXTRACTION --------

    reader = PdfReader(uploaded_file)

    text = " ".join(
        page.extract_text()
        for page in reader.pages
        if page.extract_text()
    )

    text = re.sub(r"\s+", " ", text).strip()

    st.subheader("Extracted JD")

    st.text_area(
        "Document",
        text,
        height=200
    )


    # -------- BUILD RAG --------

    if st.button("Build RAG Index"):

        with st.spinner("Creating RAG index..."):

            chunks = create_chunks(text)

            embeddings = create_embeddings(chunks)

            index = create_faiss_index(embeddings)

            st.session_state.chunks = chunks
            st.session_state.index = index

        st.success(
            f"RAG index created with {len(chunks)} chunks."
        )


    # -------- QUESTION ANSWERING --------

    if "index" in st.session_state:

        st.subheader("Ask a Question")

        question = st.text_input(
            "Ask something about the Job Description"
        )

        if st.button("Ask") and question:

            with st.spinner("Retrieving relevant information..."):

                retrieved_chunks = retrieve_chunks(
                    question,
                    st.session_state.chunks,
                    st.session_state.index
                )

                answer = generate_answer(
                    question,
                    retrieved_chunks
                )

            st.subheader("Answer")

            st.markdown(answer)

            with st.expander("Retrieved Chunks"):

                for i, (chunk, score) in enumerate(retrieved_chunks):
                    st.write(f"### Chunk {i + 1}")
                    st.write(f"Similarity score: {score:.3f}")
                    st.write(chunk)