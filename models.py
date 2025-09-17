from transformers import pipeline
from jiwer import wer
import os

include_heavy = os.getenv("INCLUDE_HEAVY_MODELS", "false").lower() in {"1", "true", "yes"}
model_names = ["openai/whisper-small"]
if include_heavy:
    model_names.append("facebook/wav2vec2-large-960h")

# Determine input audio path
audio_path = "audio_sample.wav"
if not os.path.exists(audio_path):
    if os.path.exists("temp.wav"):
        audio_path = "temp.wav"
    else:
        raise FileNotFoundError("No input audio found. Provide 'audio_sample.wav' or 'temp.wav'.")

# Optional ground truth from env variable
ground_truth = os.getenv("GROUND_TRUTH", "").strip()

for model_name in model_names:
    print(f"\nRunning model: {model_name}")
    asr = pipeline("automatic-speech-recognition", model=model_name)
    # Whisper supports True for long-form; CTC models require 'word' or 'char'
    if "wav2vec2" in model_name.lower():
        result = asr(audio_path, return_timestamps="word")
    else:
        result = asr(audio_path, return_timestamps=True)
    transcription = result["text"]

    print(f"Transcription:\n{transcription}")
    if ground_truth:
        error = wer(ground_truth, transcription)
        print(f"WER: {error}")
    else:
        print("WER: (skipped - set GROUND_TRUTH env var to enable)")
