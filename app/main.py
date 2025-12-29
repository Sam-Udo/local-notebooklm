"""
Local NotebookLM - Main Streamlit Application
A fully offline RAG system with podcast generation.
Runs on CPU without internet connection.
"""

import streamlit as st
from pathlib import Path
import time
import os

# Set page config first (must be first Streamlit command)
st.set_page_config(
    page_title="Local NotebookLM",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import our modules
from document_processor import DocumentProcessor, DocumentChunk
from rag_engine import RAGEngine
from llm_engine import LLMEngine
from podcast_generator import PodcastGenerator


# Configuration from environment or defaults
LLM_MODEL_PATH = os.getenv("LLM_MODEL_PATH", "/models/llm/model.gguf")
EMBEDDING_MODEL_PATH = os.getenv("EMBEDDING_MODEL_PATH", "/models/embeddings")
DATA_DIR = os.getenv("DATA_DIR", "/app/data")
PIPER_PATH = os.getenv("PIPER_PATH", "piper")
TTS_MODEL_PATH = os.getenv("TTS_MODEL_PATH", "/models/tts")
CPU_THREADS = int(os.getenv("CPU_THREADS", os.cpu_count() // 2))


@st.cache_resource(show_spinner=False)
def load_rag_engine():
    """Load RAG engine (cached across sessions)."""
    return RAGEngine(
        embedding_model_path=EMBEDDING_MODEL_PATH,
        persist_directory=f"{DATA_DIR}/chromadb"
    )


@st.cache_resource(show_spinner=False)
def load_llm_engine():
    """Load LLM engine (cached, takes a few seconds)."""
    return LLMEngine(
        model_path=LLM_MODEL_PATH,
        n_ctx=4096,
        n_threads=CPU_THREADS
    )


@st.cache_resource
def load_document_processor():
    """Load document processor."""
    return DocumentProcessor(chunk_size=500, chunk_overlap=50)


@st.cache_resource
def load_podcast_generator():
    """Load podcast generator."""
    return PodcastGenerator(
        piper_path=PIPER_PATH,
        model_path=TTS_MODEL_PATH,
        output_dir=f"{DATA_DIR}/podcasts"
    )


def init_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_sources" not in st.session_state:
        st.session_state.current_sources = []


def render_sidebar():
    """Render the sidebar with document management."""
    with st.sidebar:
        st.header("Your Notebook")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload Documents",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            help="Upload PDFs, Word docs, or text files"
        )
        
        # Process uploaded files
        if uploaded_files:
            if st.button("Process Documents", type="primary"):
                process_documents(uploaded_files)
        
        st.divider()
        
        # Show current sources
        st.subheader("Indexed Sources")
        rag = load_rag_engine()
        stats = rag.get_stats()
        
        if stats["total_chunks"] > 0:
            for source, count in stats["sources"].items():
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.text(f"{source[:25]}..." if len(source) > 25 else source)
                with col2:
                    if st.button("X", key=f"del_{source}", help=f"Remove {source}"):
                        rag.delete_source(source)
                        st.rerun()
            
            st.caption(f"Total: {stats['total_chunks']} chunks")
            
            if st.button("Clear All", type="secondary"):
                rag.clear_all()
                st.session_state.messages = []
                st.rerun()
        else:
            st.info("No documents uploaded yet")
        
        st.divider()
        
        # System info
        with st.expander("System Info"):
            try:
                llm = load_llm_engine()
                info = llm.get_model_info()
                st.json(info)
            except Exception as e:
                st.error(f"LLM not loaded: {e}")


def process_documents(uploaded_files):
    """Process and index uploaded documents."""
    processor = load_document_processor()
    rag = load_rag_engine()
    
    progress = st.progress(0)
    status = st.status("Processing documents...", expanded=True)
    
    total_chunks = 0
    
    for i, file in enumerate(uploaded_files):
        status.write(f"Processing: {file.name}")
        
        try:
            # Read file content
            content = file.read()
            
            # Process into chunks
            chunks = processor.process_file(file.name, content)
            
            # Index chunks
            added = rag.add_chunks(chunks, show_progress=False)
            total_chunks += added
            
            status.write(f"Added {added} chunks from {file.name}")
            
        except Exception as e:
            status.error(f"Error processing {file.name}: {e}")
        
        progress.progress((i + 1) / len(uploaded_files))
    
    status.update(label=f"Done. Indexed {total_chunks} chunks.", state="complete")
    time.sleep(1)
    st.rerun()


def render_chat():
    """Render the chat interface."""
    st.header("Chat with Your Documents")
    
    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "citations" in msg:
                with st.expander("Sources"):
                    for cite in msg["citations"]:
                        st.caption(f"From: {cite['source']} (page {cite.get('page', 'N/A')})")
    
    # Chat input
    if prompt := st.chat_input("Ask about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            
            try:
                rag = load_rag_engine()
                llm = load_llm_engine()
                
                # Check if we have documents
                stats = rag.get_stats()
                if stats["total_chunks"] == 0:
                    response = "Please upload some documents first. I can only answer questions based on your uploaded content."
                    response_placeholder.markdown(response)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response
                    })
                else:
                    # Build context from relevant chunks
                    context, citations = rag.build_context(prompt, max_tokens=2000)
                    
                    # Stream response
                    full_response = ""
                    for token in llm.rag_query(prompt, context, stream=True):
                        full_response += token
                        response_placeholder.markdown(full_response + "...")
                    
                    response_placeholder.markdown(full_response)
                    
                    # Show citations
                    if citations:
                        with st.expander("Sources"):
                            for cite in citations:
                                st.caption(f"From: {cite['source']} (page {cite.get('page', 'N/A')})")
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_response,
                        "citations": citations
                    })
                    
            except Exception as e:
                error_msg = f"Error generating response: {str(e)}"
                response_placeholder.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })


def render_podcast_tab():
    """Render the podcast generation tab."""
    st.header("Audio Overview")
    st.write("Generate a podcast-style discussion of your documents.")
    
    rag = load_rag_engine()
    stats = rag.get_stats()
    
    if stats["total_chunks"] == 0:
        st.warning("Upload documents first to generate a podcast.")
        return
    
    # Configuration
    col1, col2 = st.columns(2)
    with col1:
        duration = st.slider("Target Duration (minutes)", 2, 10, 5)
    with col2:
        sources = ["All Documents"] + list(stats["sources"].keys())
        selected_source = st.selectbox("Source", sources)
    
    if st.button("Generate Audio Overview", type="primary"):
        generate_podcast(duration, selected_source if selected_source != "All Documents" else None)


def generate_podcast(duration: int, source_filter: str = None):
    """Generate podcast from documents."""
    progress_container = st.container()
    
    with progress_container:
        status = st.status("Generating podcast...", expanded=True)
        
        try:
            # Step 1: Get document content
            status.write("Gathering document content...")
            rag = load_rag_engine()
            processor = load_document_processor()
            
            chunks = rag.get_all_chunks(source=source_filter)
            if not chunks:
                status.error("No content found")
                return
            
            # Create summary for script generation
            chunk_objs = [
                DocumentChunk(
                    text=c["text"],
                    source=c["metadata"]["source"],
                    page=c["metadata"].get("page")
                )
                for c in chunks[:50]  # Limit for context window
            ]
            summary = processor.get_summary_chunks(chunk_objs, max_chunks=15)
            
            # Step 2: Generate script
            status.write("Writing podcast script...")
            llm = load_llm_engine()
            script = llm.generate_podcast_script(summary, duration_minutes=duration)
            
            # Show script preview
            with st.expander("Script Preview"):
                st.text(script[:2000] + "..." if len(script) > 2000 else script)
            
            # Step 3: Generate audio
            status.write("Synthesizing audio (this takes a few minutes)...")
            podcast_gen = load_podcast_generator()
            
            progress_bar = st.progress(0)
            
            def update_progress(current, total):
                progress_bar.progress(current / total)
            
            output_path = podcast_gen.generate_podcast(
                script,
                output_filename=f"podcast_{int(time.time())}.mp3",
                progress_callback=update_progress
            )
            
            if output_path and Path(output_path).exists():
                status.update(label="Podcast ready.", state="complete")
                
                # Play audio
                st.audio(output_path)
                
                # Download button
                with open(output_path, "rb") as f:
                    st.download_button(
                        "Download Podcast",
                        f.read(),
                        file_name=Path(output_path).name,
                        mime="audio/mpeg"
                    )
            else:
                status.update(label="Audio generation failed. Script is available above.", state="error")
                st.info("TTS not available. You can copy the script and use an external TTS service.")
                
        except Exception as e:
            status.update(label=f"Error: {str(e)}", state="error")
            raise e


def main():
    """Main application entry point."""
    init_session_state()
    
    # Header
    st.title("Local NotebookLM")
    st.caption("Your offline AI research assistant - runs 100% on your machine")
    
    # Sidebar
    render_sidebar()
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["Chat", "Audio Overview", "About"])
    
    with tab1:
        render_chat()
    
    with tab2:
        render_podcast_tab()
    
    with tab3:
        st.markdown("""
        ## About Local NotebookLM
        
        This is a fully offline clone of Google's NotebookLM, designed to run on CPU without internet.
        
        **Features:**
        - Upload PDFs, Word docs, and text files
        - Chat with your documents using RAG (Retrieval Augmented Generation)
        - Generate podcast-style audio summaries
        - All processing happens locally - your data never leaves your machine
        
        **Technical Stack:**
        - **LLM:** Llama 3.2 3B (via llama.cpp)
        - **Embeddings:** all-MiniLM-L6-v2
        - **Vector DB:** ChromaDB
        - **TTS:** Piper (optional)
        - **Frontend:** Streamlit
        
        **Tips:**
        - For best results, upload focused documents on related topics
        - The chat works best with specific questions
        - Podcast generation takes a few minutes depending on content length
        """)


if __name__ == "__main__":
    main()

