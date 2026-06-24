import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

# ======================================
# Page Config
# ======================================

st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="",
    layout="wide"
)

# ======================================
# Title
# ======================================

st.title(" AI Video Assistant")

st.markdown("""
Analyze YouTube videos or local audio/video files using AI.

### Features
-  Speech-to-Text Transcription
-  Automatic Summarization
-  Chat with Video using RAG
""")

# ======================================
# Sidebar
# ======================================

st.sidebar.header("Input")

source = st.sidebar.text_input(
    "Enter YouTube URL or Local File Path"
)

language = st.sidebar.selectbox(
    "Select Language",
    ["english", "hinglish"]
)

analyze = st.sidebar.button(" Analyze")

# ======================================
# Run Pipeline
# ======================================

if analyze:

    if not source:
        st.warning("Please enter a YouTube URL or file path.")
        st.stop()

    with st.spinner(
        "Processing... This may take a few minutes ⏳"
    ):

        # Audio Processing
        chunks = process_input(source)

        # Transcription
        transcript = transcribe_all(chunks, language)

        # Title + Summary
        title = generate_title(transcript)
        summary = summarize(transcript)

        # Build RAG
        st.write("🔄 Building Vector Store...")
        rag_chain = build_rag_chain(transcript)

        # Save to Session State
        st.session_state["rag_chain"] = rag_chain
        st.session_state["title"] = title
        st.session_state["summary"] = summary
        st.session_state["transcript"] = transcript

    st.success("✅ Analysis Completed!")

# ======================================
# Display Results
# ======================================

if "title" in st.session_state:

    st.header(f"📌 {st.session_state['title']}")

    st.subheader("📝 Summary")
    st.write(st.session_state["summary"])

    with st.expander("📄 Full Transcript"):
        st.write(st.session_state["transcript"])

# ======================================
# Chat Section
# ======================================

if "rag_chain" in st.session_state:

    st.divider()

    st.header("💬 Chat With Your Video")

    question = st.text_input(
        "Ask anything about the video"
    )

    if st.button("Ask"):

        if question:

            answer = ask_question(
                st.session_state["rag_chain"],
                question,
                st.session_state["title"],
                st.session_state["summary"]
            )

            st.subheader("🤖 Answer")
            st.write(answer)
