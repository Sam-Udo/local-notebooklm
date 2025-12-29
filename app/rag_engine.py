"""
RAG Engine Module
Handles embeddings, vector storage, and retrieval using ChromaDB.
Optimized for CPU-only environments.
"""

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import json
from tqdm import tqdm

from document_processor import DocumentChunk


class RAGEngine:
    """
    Retrieval-Augmented Generation engine.
    Uses sentence-transformers for embeddings and ChromaDB for storage.
    """
    
    def __init__(
        self,
        embedding_model_path: str = None,
        persist_directory: str = "./data/chromadb",
        collection_name: str = "notebook"
    ):
        """
        Args:
            embedding_model_path: Path to local embedding model
            persist_directory: Where to store the vector database
            collection_name: Name of the ChromaDB collection
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Load embedding model
        # If no path given, try standard model name (will download if not cached)
        if embedding_model_path and Path(embedding_model_path).exists():
            self.embed_model = SentenceTransformer(embedding_model_path)
        else:
            # Default to the lightweight model
            self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Initialize ChromaDB with persistent storage
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        
        self.collection_name = collection_name
    
    def add_chunks(self, chunks: List[DocumentChunk], show_progress: bool = True) -> int:
        """
        Add document chunks to the vector store.
        
        Args:
            chunks: List of DocumentChunk objects to index
            show_progress: Show progress bar
        
        Returns:
            Number of chunks added
        """
        if not chunks:
            return 0
        
        # Check for existing IDs to avoid duplicates
        existing_ids = set(self.collection.get()["ids"])
        new_chunks = [c for c in chunks if c.id not in existing_ids]
        
        if not new_chunks:
            return 0
        
        # Prepare data for batch insert
        texts = [c.text for c in new_chunks]
        ids = [c.id for c in new_chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page if c.page else 0,
                "chunk_index": c.chunk_index,
                "total_chunks": c.total_chunks
            }
            for c in new_chunks
        ]
        
        # Generate embeddings in batches for memory efficiency
        batch_size = 32
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Indexing chunks")
        
        for i in iterator:
            batch_texts = texts[i:i + batch_size]
            batch_ids = ids[i:i + batch_size]
            batch_meta = metadatas[i:i + batch_size]
            
            # Generate embeddings
            embeddings = self.embed_model.encode(
                batch_texts,
                show_progress_bar=False,
                convert_to_numpy=True
            ).tolist()
            
            # Add to collection
            self.collection.add(
                documents=batch_texts,
                embeddings=embeddings,
                metadatas=batch_meta,
                ids=batch_ids
            )
        
        return len(new_chunks)
    
    def search(
        self,
        query: str,
        n_results: int = 5,
        source_filter: Optional[str] = None
    ) -> List[Dict]:
        """
        Search for relevant chunks based on query.
        
        Args:
            query: Search query text
            n_results: Number of results to return
            source_filter: Optional filter by source filename
        
        Returns:
            List of dictionaries with text, metadata, and similarity score
        """
        # Generate query embedding
        query_embedding = self.embed_model.encode(
            query,
            convert_to_numpy=True
        ).tolist()
        
        # Build where filter if source specified
        where_filter = None
        if source_filter:
            where_filter = {"source": source_filter}
        
        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                formatted.append({
                    "text": doc,
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                    # Convert distance to similarity (1 - cosine distance)
                    "similarity": 1 - results["distances"][0][i]
                })
        
        return formatted
    
    def get_all_chunks(self, source: Optional[str] = None) -> List[Dict]:
        """
        Get all chunks from the collection, optionally filtered by source.
        
        Args:
            source: Optional source filename to filter by
        
        Returns:
            List of all chunks with their metadata
        """
        where_filter = {"source": source} if source else None
        
        results = self.collection.get(
            where=where_filter,
            include=["documents", "metadatas"]
        )
        
        chunks = []
        for i, doc in enumerate(results["documents"]):
            chunks.append({
                "id": results["ids"][i],
                "text": doc,
                "metadata": results["metadatas"][i]
            })
        
        return chunks
    
    def get_sources(self) -> List[str]:
        """Get list of unique source documents in the collection."""
        all_meta = self.collection.get(include=["metadatas"])
        sources = set()
        for meta in all_meta["metadatas"]:
            if "source" in meta:
                sources.add(meta["source"])
        return sorted(list(sources))
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store."""
        all_data = self.collection.get(include=["metadatas"])
        sources = {}
        for meta in all_data["metadatas"]:
            src = meta.get("source", "unknown")
            sources[src] = sources.get(src, 0) + 1
        
        return {
            "total_chunks": len(all_data["ids"]),
            "sources": sources,
            "collection_name": self.collection_name
        }
    
    def delete_source(self, source: str) -> int:
        """
        Delete all chunks from a specific source.
        
        Args:
            source: Source filename to delete
        
        Returns:
            Number of chunks deleted
        """
        # Get IDs for this source
        results = self.collection.get(
            where={"source": source},
            include=[]
        )
        
        ids_to_delete = results["ids"]
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
        
        return len(ids_to_delete)
    
    def clear_all(self) -> int:
        """Clear all data from the collection."""
        count = self.collection.count()
        # Delete and recreate collection
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        return count
    
    def build_context(
        self,
        query: str,
        max_tokens: int = 2000,
        n_results: int = 10
    ) -> Tuple[str, List[Dict]]:
        """
        Build context string for LLM from relevant chunks.
        
        Args:
            query: User query
            max_tokens: Maximum tokens for context
            n_results: Number of results to fetch
        
        Returns:
            Tuple of (context_string, source_citations)
        """
        results = self.search(query, n_results=n_results)
        
        context_parts = []
        citations = []
        total_chars = 0
        char_limit = max_tokens * 4  # Rough token to char estimate
        
        for r in results:
            if total_chars + len(r["text"]) > char_limit:
                break
            
            context_parts.append(r["text"])
            citations.append({
                "source": r["metadata"]["source"],
                "page": r["metadata"].get("page", 0),
                "similarity": r["similarity"]
            })
            total_chars += len(r["text"])
        
        context = "\n\n---\n\n".join(context_parts)
        return context, citations

