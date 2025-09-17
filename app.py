
import streamlit as st
import os
import time
from asr_tester import ASRTester

st.title("🎤 ASR Model Accuracy POC")
st.markdown("Test and compare different Automatic Speech Recognition models")

# Sidebar for configuration
st.sidebar.header("Configuration")

# Device toggle
use_gpu = st.sidebar.toggle("Use GPU (if available)", value=True)
os.environ["USE_GPU"] = "true" if use_gpu else "false"

# Free-form model input
st.sidebar.markdown("Enter one or more Hugging Face model IDs or known keys (space or comma separated). Examples:")
st.sidebar.code("openai/whisper-small facebook/wav2vec2-base-960h\nfixie-ai/ultravox-v0_2")
models_input = st.sidebar.text_input("Model IDs", value="whisper-tiny whisper-small")

def parse_models(text: str):
    text = text.strip()
    if not text:
        return []
    if "," in text:
        return [m.strip() for m in text.split(",") if m.strip()]
    return [m.strip() for m in text.split() if m.strip()]

selected_models = parse_models(models_input)

# Audio upload
audio_file = st.file_uploader("Upload Audio File", type=["wav", "mp3", "flac", "m4a"])

# Ground truth input
ground_truth = st.text_area("Ground Truth Transcription (optional)", 
                           placeholder="Enter the correct transcription to calculate accuracy metrics...")

# Process button
if st.button("🚀 Run ASR Tests", type="primary") and audio_file:
    # Save uploaded file
    with open("temp.wav", "wb") as f:
        f.write(audio_file.read())
    
    # Initialize tester
    tester = ASRTester()
    
    # Show progress
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    if not selected_models:
        st.error("Please provide at least one model ID.")
    else:
        # Run tests
        results = []
        for i, model_key in enumerate(selected_models):
            status_text.text(f"Testing {model_key}...")
            progress_bar.progress((i + 1) / len(selected_models))
            
            result = tester.test_models([model_key], "temp.wav", ground_truth)[0]
            results.append(result)
        
        # Display results
        st.header("📊 Results")
        
        if results:
            # Create results table
            import pandas as pd
            
            results_data = []
            for result in results:
                results_data.append({
                    "Model": result.model_name,
                    "Processing Time (s)": f"{result.processing_time:.2f}",
                    "WER": f"{result.wer:.4f}" if result.wer is not None else "N/A",
                    "CER": f"{result.cer:.4f}" if result.cer is not None else "N/A",
                    "Status": "✅ Success" if not result.error_message else f"❌ {result.error_message}"
                })
            
            df = pd.DataFrame(results_data)
            st.dataframe(df, use_container_width=True)
            
            # Show transcriptions
            st.header("📝 Transcriptions")
            for result in results:
                if not result.error_message:
                    with st.expander(f"{result.model_name} - {result.model_id}"):
                        st.text_area("Transcription", result.transcription, height=200, key=f"trans_{result.model_id}")
                        if result.wer is not None:
                            st.metric("Word Error Rate", f"{result.wer:.4f}")
                            st.metric("Character Error Rate", f"{result.cer:.4f}")
                            st.metric("Word Information Lost", f"{result.wil:.4f}")
            
            # Save results
            tester.save_results(results, f"streamlit_test_{int(time.time())}")
            st.success("Results saved to 'results/' directory!")
        
        else:
            st.error("No results to display")

# Instructions
st.sidebar.markdown("---")
st.sidebar.markdown("### Instructions")
st.sidebar.markdown("""
1. **Upload an audio file** (WAV, MP3, FLAC, M4A)
2. **Enter one or more model IDs** (space/comma separated)
3. **Optionally provide ground truth** for accuracy metrics
4. **Click 'Run ASR Tests'** to start testing
5. **View results** in the table and transcriptions below

### Metrics Explained:
- **WER**: Word Error Rate (lower is better)
- **CER**: Character Error Rate (lower is better)  
- **WIL**: Word Information Lost (lower is better)
""")
