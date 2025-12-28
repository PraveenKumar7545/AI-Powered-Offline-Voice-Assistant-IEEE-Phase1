import time
import threading
import numpy as np
import whisper
import sounddevice as sd
import os
import json
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_ollama import ChatOllama
import pvporcupine
from rich.console import Console
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# ----------------------
# Console Setup
# ----------------------
console = Console()
console.print("=" * 42, style="bold cyan")
console.print("   AI-Powered Offline Rural Voice Assistant", style="bold green")
console.print("       (Weighted Model Rotation)", style="bold yellow")
console.print("=" * 42, style="bold cyan")
console.print()

# ----------------------
# Configuration & Weighted Model Rotation
# ----------------------
# Pattern: mistral, mistral, mistral, phi3, gemma:2b (then repeats)
MODEL_ROTATION = ["mistral", "mistral", "mistral", "phi3", "gemma:2b"]
current_model_index = 0

WHISPER_MODEL = "base.en"
RECORD_SECONDS = 5
SAMPLE_RATE = 16000

# Wake word settings
ACCESS_KEY = "M+HVat15pii7A7qcfUNHFvwf0M102aJPByOnIEgq0jQQYg3pUjbW9Q=="
WAKEWORD_PATH = "Listen-Up_en_windows_v3_0_0.ppn"

# Unique models for loading (no duplicates)
MODELS = ["mistral", "phi3", "gemma:2b"]

def get_next_model():
    """
    Weighted rotation:
    Q1 -> mistral
    Q2 -> mistral
    Q3 -> mistral
    Q4 -> phi3
    Q5 -> gemma:2b
    Q6 -> mistral (repeats)
    """
    global current_model_index
    model = MODEL_ROTATION[current_model_index]
    current_model_index = (current_model_index + 1) % len(MODEL_ROTATION)
    return model

# ----------------------
# Load Models & Services Once
# ----------------------
console.print("[cyan]Loading Whisper STT model...")
stt = whisper.load_model(WHISPER_MODEL)

console.print("[cyan]Loading TTS engine...")
try:
    from text2Speech import TextToSpeechService
    tts = TextToSpeechService()
except ImportError:
    import pyttsx3
    import soundfile as sf
    
    engine = pyttsx3.init()
    
    class SimpleTTS:
        def __init__(self):
            self.engine = engine
            self.engine.setProperty('rate', 150)
            self.engine.setProperty('volume', 0.9)
        
        def long_form_synthesize(self, text, exaggeration=0.5):
            rate = int(150 * max(0.7, min(1.3, exaggeration)))
            self.engine.setProperty('rate', rate)
            temp_file = "temp_speech.wav"
            self.engine.save_to_file(text, temp_file)
            self.engine.runAndWait()
            try:
                audio, sr = sf.read(temp_file, dtype="float32")
                os.remove(temp_file)
                return sr, audio
            except Exception as e:
                console.print(f"[red]TTS error: {e}")
                return 22050, np.zeros(11025, dtype=np.float32)
    
    tts = SimpleTTS()

# ----------------------
# Pre-build LLM Chains
# ----------------------
console.print("[cyan]Loading LLM models...")
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant for rural users. Keep responses concise, under 25 words."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chat_sessions = {m: InMemoryChatMessageHistory() for m in MODELS}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    return chat_sessions[session_id]

LLMS = {model_name: ChatOllama(model=model_name, base_url="http://localhost:11434") for model_name in MODELS}
CHAINS = {}

for model_name in MODELS:
    base_chain = prompt_template | LLMS[model_name]
    CHAINS[model_name] = RunnableWithMessageHistory(
        base_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

# ----------------------
# Knowledge Base
# ----------------------
RURAL_KB_PATH = "logs/rural_knowledge.json"

def load_knowledge_base():
    if os.path.exists(RURAL_KB_PATH):
        with open(RURAL_KB_PATH, "r") as f:
            return json.load(f)
    
    default_kb = {
        "agriculture": [
            {"keyword": "pest control maize", "response": "Use neem oil spray or introduce ladybugs. Remove affected plants."},
            {"keyword": "poor soil", "response": "Add organic compost or manure. Rotate crops to improve fertility."},
            {"keyword": "save water farming", "response": "Use drip irrigation and mulch to retain soil moisture."},
            {"keyword": "crop failure", "response": "Check nutrients, pests, or drought. Add compost and consult experts."},
            {"keyword": "store crops", "response": "Keep in dry, ventilated storage. Use airtight containers."}
        ],
        "health": [
            {"keyword": "fever", "response": "Rest, stay hydrated, use cool cloth. Visit clinic if it lasts."},
            {"keyword": "cut wound", "response": "Clean with water, apply antiseptic, cover with bandage."},
            {"keyword": "stomach pain", "response": "Avoid heavy food, drink water, rest. See doctor if persists."},
            {"keyword": "prevent malaria", "response": "Use mosquito nets, wear long sleeves, remove standing water."},
            {"keyword": "find doctor", "response": "Ask community leaders for nearest clinic or health worker."},
            {"keyword": "headache", "response": "Rest in quiet place, stay hydrated. See doctor if severe."},
            {"keyword": "diarrhea", "response": "Drink boiled water with ORS. Avoid dairy. Consult if severe."},
            {"keyword": "cold cough", "response": "Gargle salt water, rest, use steam inhalation."},
            {"keyword": "skin infection", "response": "Keep clean, apply antiseptic. See doctor if spreading."}
        ],
        "general_knowledge": [
            {"keyword": "organic farming", "response": "Farming without chemicals, using compost and natural methods."},
            {"keyword": "purify water", "response": "Boil water for 10 minutes or use purification tablets."},
            {"keyword": "quality seeds", "response": "Contact local agricultural cooperatives or trusted markets."},
            {"keyword": "composting", "response": "Turning food scraps and leaves into natural fertilizer."},
            {"keyword": "prime minister india", "response": "Narendra Modi is the Prime Minister of India."}
        ],
        "reasoning": [
            {"keyword": "plant now", "response": "Check soil moisture and weather. Plant if rain expected soon."},
            {"keyword": "crops yellowing", "response": "Possible nutrient deficiency or overwatering. Test soil."},
            {"keyword": "drought crops", "response": "Select drought-resistant crops like millet or sorghum."},
            {"keyword": "crop rotation", "response": "Alternate crops like legumes and grains for soil health."}
        ],
        "assistant_behavior": [
            {"keyword": "assistant help", "response": "Say 'Listen Up', ask a question, and I'll answer."},
            {"keyword": "what can you do", "response": "I answer about farming, health, and general topics."}
        ]
    }
    
    os.makedirs("logs", exist_ok=True)
    with open(RURAL_KB_PATH, "w") as f:
        json.dump(default_kb, f, indent=4)
    return default_kb

RURAL_KB = load_knowledge_base()

# Pre-index for fast lookup
KB_INDEX = []
for category, entries in RURAL_KB.items():
    for entry in entries:
        keyword_set = frozenset(entry["keyword"].lower().split())
        KB_INDEX.append((category, keyword_set, entry["response"]))

def check_knowledge_base(query):
    query_words = set(query.lower().split())
    best_response, best_category, best_score = None, None, 0.0
    
    for category, keyword_set, response in KB_INDEX:
        if not keyword_set:
            continue
        overlap = len(query_words & keyword_set) / len(keyword_set)
        if overlap > best_score and overlap > 0.5:
            best_score = overlap
            best_response = response
            best_category = category
    
    return (best_response, best_category) if best_response else (None, None)

# ----------------------
# Core Functions
# ----------------------
def transcribe(audio_np):
    result = stt.transcribe(audio_np, fp16=False, language="en")
    return result["text"].strip()

def record_audio(seconds=RECORD_SECONDS):
    console.print(f"[dim]Recording for {seconds} seconds... Speak now[/dim]")
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="int16")
    sd.wait()
    return audio.reshape(-1).astype(np.float32) / 32768.0

def get_llm_response(model_name, text):
    start = time.time()
    try:
        response = CHAINS[model_name].invoke(
            {"input": text},
            config={"configurable": {"session_id": model_name}}
        )
        elapsed = time.time() - start
        return model_name, response.content.strip(), elapsed
    except Exception as e:
        console.print(f"[red]Error with {model_name}: {e}")
        return model_name, "Sorry, I had a problem processing that.", time.time() - start

def analyze_emotion(text):
    score = 0.5
    if any(c in text for c in ['!', '?']):
        score += 0.1
    if any(w in text.lower() for w in ['urgent', 'emergency', 'terrible', 'help']):
        score += 0.2
    return min(0.9, max(0.3, score))

def play_audio(sample_rate, audio_array):
    sd.play(audio_array, sample_rate)
    sd.wait()

# ----------------------
# Logging
# ----------------------
os.makedirs("logs", exist_ok=True)
log_file = f"logs/session_{int(time.time())}.txt"
log_handle = open(log_file, "a", buffering=1, encoding="utf-8")

def log_interaction(question, source, response, latency):
    log_handle.write(f"Q: {question}\n")
    log_handle.write(f"Model: {source}\n")
    log_handle.write(f"Response: {response}\n")
    log_handle.write(f"Latency: {latency:.2f}s\n")
    log_handle.write("-" * 40 + "\n")

# ----------------------
# Main Processing
# ----------------------
def process_question():
    audio_np = record_audio()
    
    if audio_np.size < 1000:
        console.print("[red]No audio recorded.")
        return

    text = transcribe(audio_np)
    console.print(f"[yellow]You said: {text}")

    if not text or len(text.strip()) < 2:
        console.print("[red]Could not understand. Please try again.")
        return

    if text.lower().strip() in ["exit", "quit",'quit.', 'Quit',"stop.", "goodbye", "bye",'stop','Exit.','Exit']:
        console.print("[red]Goodbye! Exiting assistant...")
        log_handle.close()
        os._exit(0)

    # Check knowledge base first
    kb_response, category = check_knowledge_base(text)
    if kb_response:
        console.print(f"[green]📚 Knowledge Base ({category}):")
        console.print(f"[cyan]{kb_response}")
        sr, audio = tts.long_form_synthesize(kb_response, exaggeration=analyze_emotion(kb_response))
        play_audio(sr, audio)
        log_interaction(text, f"KB-{category}", kb_response, 0.0)
        return

    # --- WEIGHTED MODEL ROTATION ---
    selected_model = get_next_model()
    console.print(f"[dim]Thinking with {selected_model}...[/dim]")
    
    model_name, response_text, latency = get_llm_response(selected_model, text)
    
    console.print(f"[green]🤖 {model_name} ({latency:.2f}s):")
    console.print(f"[cyan]{response_text}")
    
    sr, audio = tts.long_form_synthesize(response_text, exaggeration=analyze_emotion(response_text))
    play_audio(sr, audio)
    log_interaction(text, model_name, response_text, latency)

# ----------------------
# Wake Word Detection
# ----------------------
def detect_wake_word():
    porcupine = pvporcupine.create(access_key=ACCESS_KEY, keyword_paths=[WAKEWORD_PATH])
    
    console.print("[green]✓ Assistant ready!")
    console.print("[blue]Say 'Listen Up' to activate...\n")
    console.print("[dim]Model rotation: mistral(3x) → phi3(1x) → gemma(1x) → repeat[/dim]\n")
    
    try:
        while True:
            triggered = threading.Event()
            
            def audio_callback(indata, frames, time_info, status):
                if status:
                    console.print(f"[yellow]Audio warning: {status}")
                pcm = np.frombuffer(indata, dtype=np.int16)
                if porcupine.process(pcm) >= 0:
                    triggered.set()
            
            with sd.RawInputStream(
                samplerate=porcupine.sample_rate,
                blocksize=porcupine.frame_length,
                dtype="int16",
                channels=1,
                callback=audio_callback
            ):
                while not triggered.is_set():
                    time.sleep(0.01)
            
            console.print("\n[green]🎤 Wake word detected! Listening...")
            process_question()
            console.print("\n[blue]Say 'Listen Up' to ask another question...")
    
    except KeyboardInterrupt:
        console.print("\n[red]Stopped by user. Goodbye!")
    
    finally:
        porcupine.delete()
        log_handle.close()

# ----------------------
# Entry Point
# ----------------------
if __name__ == "__main__":
    try:
        detect_wake_word()
    except Exception as e:
        console.print(f"[red]Fatal error: {e}")
        console.print_exception(show_locals=True)
        log_handle.close()
        os._exit(1)