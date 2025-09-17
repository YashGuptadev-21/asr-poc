from transformers import pipeline
from jiwer import wer
import os

# NOTE: This script previously hardcoded a single model and audio path.
# It has been deprecated in favor of free-form model selection via:
#   - asr_tester.py  (CLI with --models or interactive prompt)
#   - run_tests.py   (interactive prompt)
#   - app.py         (Streamlit UI with free-form model IDs)
# Keeping the code as a reference, commented out below.

print("This script is deprecated. Use 'asr_tester.py' or 'run_tests.py' to test arbitrary models.")

# # Initialize ASR pipeline (you can load multiple models)
# asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")
# 
# # Example input audio and ground truth
# audio_path = "audio_sample.wav"
# if not os.path.exists(audio_path):
#     if os.path.exists("temp.wav"):
#         audio_path = "temp.wav"
#     else:
#         raise FileNotFoundError("No input audio found. Provide 'audio_sample.wav' or 'temp.wav'.")
# 
# ground_truth = "This is the correct transcription of the audio."
# 
# # Run inference (enable timestamps for long-form audio)
# result = asr(audio_path, return_timestamps=True)
# transcription = result["text"]
# 
# # Calculate Word Error Rate
# error = wer(ground_truth, transcription)
# 
# print(f"Transcription:\n{transcription}")
# print(f"WER (lower is better): {error}")
# 
# 


