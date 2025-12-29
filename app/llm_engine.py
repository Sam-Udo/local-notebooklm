"""
LLM Engine Module
Wraps llama.cpp for CPU-optimized inference.
"""

from llama_cpp import Llama
from typing import Generator, Optional, Dict, List, Union
import os


class LLMEngine:
    """
    Wrapper for llama.cpp Python bindings.
    Optimized for CPU inference with configurable threading.
    """
    
    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_threads: Optional[int] = None,
        n_batch: int = 512,
        verbose: bool = False
    ):
        """
        Args:
            model_path: Path to the GGUF model file
            n_ctx: Context window size (max tokens in context)
            n_threads: Number of CPU threads (defaults to half of available cores)
            n_batch: Batch size for prompt processing
            verbose: Show llama.cpp logs
        """
        # Default to half of available cores for good balance
        if n_threads is None:
            n_threads = max(1, os.cpu_count() // 2)
        
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        
        # Load the model
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_batch=n_batch,
            n_gpu_layers=0,  # Force CPU only
            verbose=verbose
        )
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: Optional[List[str]] = None,
        stream: bool = False
    ) -> Union[str, Generator[str, None, None]]:
        """
        Generate text completion.
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 = deterministic)
            top_p: Nucleus sampling parameter
            stop: Stop sequences
            stream: If True, yields tokens as they are generated
        
        Returns:
            Generated text or generator of tokens
        """
        if stop is None:
            stop = ["<|eot_id|>", "<|end|>", "</s>"]
        
        if stream:
            return self._stream_generate(
                prompt, max_tokens, temperature, top_p, stop
            )
        else:
            output = self.llm(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop
            )
            return output["choices"][0]["text"].strip()
    
    def _stream_generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop: List[str]
    ) -> Generator[str, None, None]:
        """Internal streaming generator."""
        for output in self.llm(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            stream=True
        ):
            token = output["choices"][0]["text"]
            yield token
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        stream: bool = False
    ) -> Union[str, Generator[str, None, None]]:
        """
        Chat completion with message history.
        Uses Llama 3 chat format.
        
        Args:
            messages: List of {"role": "system|user|assistant", "content": "..."}
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            stream: Stream tokens
        
        Returns:
            Assistant response
        """
        prompt = self._format_chat_prompt(messages)
        return self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=stream
        )
    
    def _format_chat_prompt(self, messages: List[Dict[str, str]]) -> str:
        """
        Format messages into Llama 3 chat format.
        """
        formatted = "<|begin_of_text|>"
        
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            
            if role == "system":
                formatted += f"<|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>"
            elif role == "user":
                formatted += f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>"
            elif role == "assistant":
                formatted += f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
        
        # Add the assistant header to prompt generation
        formatted += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        return formatted
    
    def rag_query(
        self,
        query: str,
        context: str,
        stream: bool = True
    ) -> Union[str, Generator[str, None, None]]:
        """
        Answer a query based on provided context (RAG pattern).
        
        Args:
            query: User's question
            context: Retrieved context from documents
            stream: Stream the response
        
        Returns:
            Answer grounded in the context
        """
        system_prompt = """You are a helpful research assistant. Your job is to answer questions based strictly on the provided context.

Rules:
1. Only use information from the context below
2. If the context doesn't contain the answer, say "I don't have enough information in the documents to answer this"
3. Be concise and direct
4. When relevant, mention which document or section your answer comes from"""

        user_prompt = f"""Context from uploaded documents:
---
{context}
---

Question: {query}

Answer based on the context above:"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        return self.chat(messages, stream=stream)
    
    def generate_podcast_script(
        self,
        document_summary: str,
        duration_minutes: int = 5
    ) -> str:
        """
        Generate a podcast-style dialogue script from document content.
        
        Args:
            document_summary: Condensed content from documents
            duration_minutes: Target duration (affects script length)
        
        Returns:
            Dialogue script with speaker labels
        """
        # Estimate word count based on typical speech rate (150 words/minute)
        target_words = duration_minutes * 150
        
        system_prompt = """You are a podcast script writer. Create engaging dialogue between two hosts discussing the material provided.

Format your script exactly like this:
ALEX: [enthusiastic, curious host who asks good questions]
SAM: [knowledgeable host who explains things clearly]

Guidelines:
- Start with a brief intro about the topic
- Use natural conversational language
- Include questions and explanations
- Add occasional humor or interesting observations
- End with key takeaways
- Each speaker line should be 1-3 sentences"""

        user_prompt = f"""Create a {duration_minutes}-minute podcast script (approximately {target_words} words) discussing this content:

---
{document_summary}
---

Write the full dialogue script:"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Use lower temperature for more coherent scripts
        prompt = self._format_chat_prompt(messages)
        return self.generate(
            prompt,
            max_tokens=2048,
            temperature=0.6,
            stream=False
        )
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        return {
            "model_path": self.model_path,
            "context_size": self.n_ctx,
            "threads": self.n_threads
        }

