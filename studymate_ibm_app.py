import streamlit as st
import PyPDF2
import pytesseract
from PIL import Image
import fitz  # PyMuPDF
import faiss
import io
import sqlite3
import numpy as np
import torch
import speech_recognition as sr
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from sentence_transformers import SentenceTransformer

# Load Granite models
@st.cache_resource
def load_models():
    # Embedding model (Granite multilingual)
    embed_model = SentenceTransformer("ibm-granite/granite-embedding-107m-multilingual")

    # Instruction-following model (Granite 3.3 8B)
    model_id = "ibm-granite/granite-3.3-8b-instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
    qa = pipeline("text-generation", model=model, tokenizer=tokenizer, device=0 if torch.cuda.is_available() else -1, max_new_tokens=256)
    return embed_model, qa

embedder, generator = load_models()

# Text-based PDF extraction
def extract_text_pdf(uploaded_file):
    reader = PyPDF2.PdfReader(uploaded_file)
    texts = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            texts.append((f"Page {i+1}", text))
    return texts

# OCR for image-based PDFs
def extract_text_ocr(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    texts = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap()
        img = Image.open(io.BytesIO(pix.tobytes()))
        text = pytesseract.image_to_string(img)
        if text:
            texts.append((f"Page {page_num+1}", text))
    return texts

# Build FAISS index
def build_faiss_index(text_chunks):
    texts = [chunk[1] for chunk in text_chunks]
    vectors = embedder.encode(texts, convert_to_numpy=True)
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(vectors))
    return index, texts

# Retrieve top K relevant chunks
def get_top_k_chunks(query, texts, index, k=3):
    q_vector = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(q_vector, k)
    return [texts[i] for i in indices[0]]

# Generate answer from context
def generate_answer(query, context):
    prompt = f"<|system|>\nYou are a helpful assistant.\n<|user|>\nContext:\n{context}\n\nQuestion: {query}\n<|assistant|>\n"
    result = generator(prompt)[0]["generated_text"]
    return result.strip()

# Voice input using microphone
def get_voice_input():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("Listening...")
        audio = r.listen(source)
        try:
            text = r.recognize_google(audio)
            st.success(f"You said: {text}")
            return text
        except sr.UnknownValueError:
            st.error("Could not understand audio.")
        except sr.RequestError:
            st.error("Speech Recognition error.")
    return None

# Initialize SQLite database
def init_db():
    conn = sqlite3.connect("studymate_history.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            answer TEXT
        )
    """)
    conn.commit()
    return conn

def save_history(conn, question, answer):
    cursor = conn.cursor()
    cursor.execute("INSERT INTO history (question, answer) VALUES (?, ?)", (question, answer))
    conn.commit()

# Streamlit UI
st.set_page_config(page_title="StudyMate with Granite", layout="wide")
st.title("🧠 StudyMate — Powered by IBM Granite")
st.markdown("Upload a PDF, ask a question, and receive AI-powered answers.")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")
doc_type = st.radio("PDF Type", ["Text-based", "Image-based (OCR)"])

if uploaded_file:
    text_chunks = extract_text_pdf(uploaded_file) if doc_type == "Text-based" else extract_text_ocr(uploaded_file)
    if text_chunks:
        index, plain_texts = build_faiss_index(text_chunks)
        conn = init_db()
        input_mode = st.radio("Choose Input Method", ["Type", "Voice"])
        query = ""

        if input_mode == "Type":
            query = st.text_input("Enter your question:")
        else:
            if st.button("Start Voice Input"):
                query = get_voice_input()

        if query:
            top_chunks = get_top_k_chunks(query, plain_texts, index)
            combined_context = "\n\n".join(top_chunks)
            answer = generate_answer(query, combined_context)
            st.subheader("📌 Answer:")
            st.write(answer)
            st.markdown("---")
            st.subheader("📚 Context Used:")
            st.write(combined_context)
            save_history(conn, query, answer)

if st.checkbox("📜 Show Previous Q&A"):
    conn = init_db()
    cursor = conn.cursor()
    cursor.execute("SELECT question, answer FROM history")
    rows = cursor.fetchall()
    for q, a in rows:
        st.markdown(f"**Q:** {q}")
        st.markdown(f"**A:** {a}")
        st.markdown("---")
