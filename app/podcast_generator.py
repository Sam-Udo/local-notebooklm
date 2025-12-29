"""
Podcast Generator Module
Creates audio from document content using Piper TTS.
Generates a two-speaker dialogue like NotebookLM.
"""

import subprocess
import re
import json
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from pydub import AudioSegment
import tempfile
import os


class PodcastGenerator:
    """
    Generates podcast-style audio from text content.
    Uses Piper TTS for CPU-efficient speech synthesis.
    """
    
    def __init__(
        self,
        piper_path: str = "piper",
        model_path: str = None,
        output_dir: str = "./data/podcasts"
    ):
        """
        Args:
            piper_path: Path to piper executable
            model_path: Path to piper voice model (.onnx file)
            output_dir: Directory to save generated podcasts
        """
        self.piper_path = piper_path
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Speaker voice configurations
        # These can be adjusted based on available Piper voices
        self.speakers = {
            "ALEX": {
                "voice": "en_US-amy-medium",  # Female voice
                "rate": 1.0,
                "description": "Enthusiastic, curious"
            },
            "SAM": {
                "voice": "en_US-ryan-medium",  # Male voice
                "rate": 0.95,
                "description": "Knowledgeable, calm"
            }
        }
    
    def parse_script(self, script: str) -> List[Tuple[str, str]]:
        """
        Parse a dialogue script into speaker-line pairs.
        
        Args:
            script: Script text with format "SPEAKER: line"
        
        Returns:
            List of (speaker, line) tuples
        """
        lines = []
        
        # Pattern matches "ALEX:" or "SAM:" at start of line
        pattern = r'^(ALEX|SAM):\s*(.+?)(?=^(?:ALEX|SAM):|\Z)'
        
        # Find all matches (DOTALL for multiline, MULTILINE for ^ matching)
        matches = re.findall(pattern, script, re.MULTILINE | re.DOTALL)
        
        for speaker, text in matches:
            # Clean up the text
            cleaned = text.strip()
            if cleaned:
                lines.append((speaker.upper(), cleaned))
        
        # Fallback: simple line-by-line parsing
        if not lines:
            for line in script.split('\n'):
                line = line.strip()
                if line.startswith("ALEX:"):
                    lines.append(("ALEX", line[5:].strip()))
                elif line.startswith("SAM:"):
                    lines.append(("SAM", line[4:].strip()))
        
        return lines
    
    def synthesize_line(
        self,
        text: str,
        speaker: str,
        output_path: str
    ) -> bool:
        """
        Synthesize a single line of dialogue.
        
        Args:
            text: Text to speak
            speaker: Speaker name (ALEX or SAM)
            output_path: Path to save the WAV file
        
        Returns:
            True if successful
        """
        voice_config = self.speakers.get(speaker, self.speakers["ALEX"])
        
        # Build piper command
        # Piper reads from stdin and writes to stdout by default
        cmd = [
            self.piper_path,
            "--model", self.model_path or f"/models/tts/{voice_config['voice']}.onnx",
            "--output_file", output_path
        ]
        
        try:
            # Run piper with text input
            result = subprocess.run(
                cmd,
                input=text,
                capture_output=True,
                text=True,
                timeout=60
            )
            
            if result.returncode != 0:
                print(f"Piper error: {result.stderr}")
                return False
            
            return Path(output_path).exists()
            
        except subprocess.TimeoutExpired:
            print(f"Piper timeout for: {text[:50]}...")
            return False
        except FileNotFoundError:
            print(f"Piper not found at: {self.piper_path}")
            return False
    
    def generate_podcast(
        self,
        script: str,
        output_filename: str = "podcast.mp3",
        progress_callback=None
    ) -> Optional[str]:
        """
        Generate full podcast audio from script.
        
        Args:
            script: Dialogue script with speaker labels
            output_filename: Name for output file
            progress_callback: Optional callback(current, total) for progress
        
        Returns:
            Path to generated audio file, or None if failed
        """
        lines = self.parse_script(script)
        
        if not lines:
            print("No dialogue lines found in script")
            return None
        
        # Create temp directory for audio chunks
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_chunks = []
            
            for i, (speaker, text) in enumerate(lines):
                if progress_callback:
                    progress_callback(i + 1, len(lines))
                
                chunk_path = os.path.join(temp_dir, f"chunk_{i:04d}.wav")
                
                if self.synthesize_line(text, speaker, chunk_path):
                    audio_chunks.append(chunk_path)
                else:
                    # If synthesis fails, try with fallback
                    print(f"Warning: Failed to synthesize line {i + 1}")
            
            if not audio_chunks:
                print("No audio chunks generated")
                return None
            
            # Combine all chunks
            output_path = self.output_dir / output_filename
            self._combine_audio(audio_chunks, str(output_path))
            
            return str(output_path)
    
    def _combine_audio(
        self,
        chunk_paths: List[str],
        output_path: str,
        pause_ms: int = 300
    ):
        """
        Combine audio chunks with pauses between them.
        
        Args:
            chunk_paths: List of paths to WAV files
            output_path: Output file path
            pause_ms: Milliseconds of silence between chunks
        """
        # Create silence segment
        silence = AudioSegment.silent(duration=pause_ms)
        
        # Load and combine chunks
        combined = AudioSegment.empty()
        
        for path in chunk_paths:
            try:
                chunk = AudioSegment.from_wav(path)
                combined += chunk + silence
            except Exception as e:
                print(f"Error loading {path}: {e}")
                continue
        
        # Export as MP3
        if output_path.endswith(".mp3"):
            combined.export(output_path, format="mp3", bitrate="128k")
        else:
            combined.export(output_path, format="wav")
    
    def estimate_duration(self, script: str) -> float:
        """
        Estimate podcast duration in minutes.
        Based on average speech rate of 150 words per minute.
        
        Args:
            script: Dialogue script
        
        Returns:
            Estimated duration in minutes
        """
        lines = self.parse_script(script)
        total_words = sum(len(text.split()) for _, text in lines)
        return total_words / 150.0
    
    def get_available_voices(self) -> List[Dict]:
        """List available Piper voices (if installed)."""
        voices = []
        for name, config in self.speakers.items():
            voices.append({
                "name": name,
                "voice": config["voice"],
                "description": config["description"]
            })
        return voices


class SimpleTTS:
    """
    Fallback TTS using pyttsx3 for systems without Piper.
    Less natural but works everywhere.
    """
    
    def __init__(self):
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.available = True
        except:
            self.available = False
    
    def synthesize(self, text: str, output_path: str) -> bool:
        """Generate speech to file."""
        if not self.available:
            return False
        
        try:
            self.engine.save_to_file(text, output_path)
            self.engine.runAndWait()
            return True
        except Exception as e:
            print(f"TTS error: {e}")
            return False

