"""
Document Processor Module
Handles PDF, DOCX, and text file parsing with smart chunking for RAG.
"""

import fitz  # PyMuPDF
import tiktoken
from pathlib import Path
from typing import List, Dict, Optional
from docx import Document as DocxDocument
import hashlib


class DocumentChunk:
    """
    Represents a chunk of text from a document.
    Stores the text, source info, and metadata for retrieval.
    """
    
    def __init__(
        self,
        text: str,
        source: str,
        page: Optional[int] = None,
        chunk_index: int = 0,
        total_chunks: int = 1
    ):
        self.text = text
        self.source = source
        self.page = page
        self.chunk_index = chunk_index
        self.total_chunks = total_chunks
        # Create a unique ID for this chunk
        self.id = self._generate_id()
    
    def _generate_id(self) -> str:
        """Generate unique ID based on content and source."""
        content = f"{self.source}:{self.page}:{self.chunk_index}:{self.text[:100]}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def to_dict(self) -> Dict:
        """Convert chunk to dictionary for storage."""
        return {
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks
        }


class DocumentProcessor:
    """
    Processes documents into chunks for RAG indexing.
    Supports PDF, DOCX, TXT, and MD files.
    """
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        encoding_name: str = "cl100k_base"
    ):
        """
        Args:
            chunk_size: Target size of each chunk in tokens
            chunk_overlap: Number of overlapping tokens between chunks
            encoding_name: Tokenizer encoding (cl100k_base works well)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = tiktoken.get_encoding(encoding_name)
    
    def process_file(self, file_path: str, file_content: bytes = None) -> List[DocumentChunk]:
        """
        Process a file and return list of chunks.
        
        Args:
            file_path: Path or name of the file
            file_content: Optional bytes content (for uploaded files)
        
        Returns:
            List of DocumentChunk objects
        """
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix == ".pdf":
            return self._process_pdf(file_path, file_content)
        elif suffix == ".docx":
            return self._process_docx(file_path, file_content)
        elif suffix in [".txt", ".md"]:
            return self._process_text(file_path, file_content)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
    
    def _process_pdf(self, file_path: str, file_content: bytes = None) -> List[DocumentChunk]:
        """Extract text from PDF and chunk it."""
        chunks = []
        
        # Open PDF from bytes or path
        if file_content:
            doc = fitz.open(stream=file_content, filetype="pdf")
        else:
            doc = fitz.open(file_path)
        
        source_name = Path(file_path).name
        
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text()
            if text.strip():
                page_chunks = self._chunk_text(text, source_name, page_num)
                chunks.extend(page_chunks)
        
        doc.close()
        return chunks
    
    def _process_docx(self, file_path: str, file_content: bytes = None) -> List[DocumentChunk]:
        """Extract text from DOCX and chunk it."""
        import io
        
        if file_content:
            doc = DocxDocument(io.BytesIO(file_content))
        else:
            doc = DocxDocument(file_path)
        
        source_name = Path(file_path).name
        
        # Get all paragraphs text
        full_text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
        
        return self._chunk_text(full_text, source_name)
    
    def _process_text(self, file_path: str, file_content: bytes = None) -> List[DocumentChunk]:
        """Process plain text or markdown file."""
        if file_content:
            text = file_content.decode("utf-8")
        else:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        
        source_name = Path(file_path).name
        return self._chunk_text(text, source_name)
    
    def _chunk_text(
        self,
        text: str,
        source: str,
        page: Optional[int] = None
    ) -> List[DocumentChunk]:
        """
        Split text into overlapping chunks based on token count.
        Uses a sliding window approach for better context preservation.
        """
        if not text.strip():
            return []
        
        # Tokenize the text
        tokens = self.tokenizer.encode(text)
        
        if len(tokens) <= self.chunk_size:
            # Small text, return as single chunk
            return [DocumentChunk(
                text=text,
                source=source,
                page=page,
                chunk_index=0,
                total_chunks=1
            )]
        
        chunks = []
        start = 0
        chunk_index = 0
        
        # Calculate how many chunks we'll create
        step = self.chunk_size - self.chunk_overlap
        total_chunks = (len(tokens) - self.chunk_overlap) // step + 1
        
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            
            chunks.append(DocumentChunk(
                text=chunk_text,
                source=source,
                page=page,
                chunk_index=chunk_index,
                total_chunks=total_chunks
            ))
            
            chunk_index += 1
            start += step
            
            # Avoid creating tiny trailing chunks
            if len(tokens) - start < self.chunk_overlap:
                break
        
        return chunks
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in a text string."""
        return len(self.tokenizer.encode(text))
    
    def get_summary_chunks(self, chunks: List[DocumentChunk], max_chunks: int = 10) -> str:
        """
        Get a condensed view of document chunks for summarization.
        Useful for podcast script generation where we need the full picture.
        """
        if len(chunks) <= max_chunks:
            return "\n\n---\n\n".join([c.text for c in chunks])
        
        # Sample evenly from the document
        step = len(chunks) // max_chunks
        sampled = [chunks[i] for i in range(0, len(chunks), step)][:max_chunks]
        return "\n\n---\n\n".join([c.text for c in sampled])

