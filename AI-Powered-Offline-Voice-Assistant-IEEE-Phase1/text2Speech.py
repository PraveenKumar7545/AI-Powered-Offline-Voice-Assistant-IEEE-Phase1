import pyttsx3
import tempfile
import soundfile as sf
import numpy as np
import re
import os
from datetime import datetime

class TextToSpeechService:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)
        self.engine.setProperty('volume', 0.9)
        self.sample_rate = 16000

    def synthesize(self, text):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name
        
        self.engine.save_to_file(text, temp_path)
        self.engine.runAndWait()
        
        try:
            data, sr = sf.read(temp_path, dtype="float32")
            os.unlink(temp_path)
            return sr, data
        except Exception as e:
            print(f"Error reading audio file: {e}")
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            return self.sample_rate, np.zeros(int(0.5 * self.sample_rate))

    def long_form_synthesize(self, text, audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.5):
        # Offline-friendly sentence splitting using regex (no NLTK needed)
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
        
        # If no sentences found, treat entire text as one sentence
        if not sentences:
            sentences = [text]
        
        pieces = []
        # Reduced silence padding for faster response (0.15 seconds)
        silence = np.zeros(int(0.15 * self.sample_rate))
        
        for sentence in sentences:
            if len(sentence.strip()) > 0:
                sr, audio = self.synthesize(sentence)
                pieces.append(audio)
                pieces.append(silence.copy())
        
        if not pieces:
            return self.sample_rate, np.zeros(int(0.05 * self.sample_rate))
        
        return sr, np.concatenate(pieces)

    def save_voice_sample(self, text, output_path, audio_prompt_path=None):
        self.engine.save_to_file(text, output_path)
        self.engine.runAndWait()
        return os.path.exists(output_path)


# ----------------------
# Test TTS if run directly
# ----------------------
if __name__ == "__main__":
    tts = TextToSpeechService()
    print("Testing TTS...")
    
    test_text = "Hello, this is a test of the text to speech system. It works offline."
    sr, audio = tts.long_form_synthesize(test_text)
    
    print(f"Generated audio with sample rate: {sr}")
    print(f"Audio length: {len(audio)} samples ({len(audio)/sr:.2f} seconds)")
    
    # Save test output
    os.makedirs("voices", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"voices/test_output_{timestamp}.wav"
    sf.write(output_file, audio, sr)
    print(f"Saved test output to {output_file}")