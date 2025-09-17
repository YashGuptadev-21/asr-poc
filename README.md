# ASR Model Testing POC

A comprehensive framework for testing and comparing Automatic Speech Recognition (ASR) models. This POC is designed to start with smaller, faster models and scale up to larger, more accurate models as needed.

## Features

- 🚀 **Multiple Model Support**: Test any Hugging Face ASR model by ID (Whisper, Wav2Vec2, Ultravox, etc.)
- 📊 **Comprehensive Metrics**: WER, CER, WIL accuracy measurements
- ⚡ **Scalable Design**: Start with tiny models, scale to large ones
- 🎯 **Easy Configuration**: Free-form model selection via CLI or UI
- 📈 **Results Export**: Save results in JSON and CSV formats
- 🌐 **Web Interface**: Streamlit app for interactive testing

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Test with Command Line (free-form models)

```bash
# Provide models explicitly
python asr_tester.py /path/to/audio.wav --models openai/whisper-small facebook/wav2vec2-base-960h

# Or get an interactive prompt if you omit --models
python asr_tester.py /path/to/audio.wav
# Then enter: openai/whisper-small, facebook/wav2vec2-base-960h

# With ground truth for metrics
python asr_tester.py /path/to/audio.wav --models openai/whisper-tiny --ground-truth "Your ground truth text here"

# Force CPU
USE_GPU=false python asr_tester.py /path/to/audio.wav --models openai/whisper-small

# Simple runner (interactive prompt)
python run_tests.py
```

### 3. Run the Web Interface (free-form models)

```bash
streamlit run app.py
```

- Enter one or more model IDs (space/comma separated), e.g. `openai/whisper-small fixie-ai/ultravox-v0_2`.
- Toggle GPU usage in the sidebar.

## Model Categories (reference)

You can still use the built-in keys if you prefer:

- `whisper-tiny`, `whisper-base`, `whisper-small`, `whisper-medium`, `whisper-large`
- `wav2vec2-base`, `wav2vec2-large`
- `ultravox-v0_2`

But any valid Hugging Face model ID is accepted (unknown types run with generic settings).

## Usage Examples

```python
from asr_tester import ASRTester

tester = ASRTester()
# Mix of known keys and raw IDs
models = [
    "whisper-small",
    "facebook/wav2vec2-base-960h",
    "fixie-ai/ultravox-v0_2",
    "openai/whisper-base"
]
results = tester.test_models(models, "audio.wav", "ground truth text")

tester.print_comparison(results)
tester.save_results(results, "custom_models_test")
```

## Configuration

### Environment Variables

- `USE_GPU=true/false`: Enable/disable GPU usage (default: true)
- `GROUND_TRUTH`: Optional ground truth for simple scripts (deprecated)

### Notes on Model Types

- Whisper: timestamps supported when `return_timestamps=True`
- Wav2Vec2: timestamps not requested by default
- Ultravox: uses `trust_remote_code=True` and 16k audio via `librosa`
- Other/unknown: runs with generic `pipeline("automatic-speech-recognition")`

## File Structure

```
test-asr-poc/
├── asr_tester.py          # Main testing framework (free-form models)
├── app.py                 # Streamlit web interface (free-form models + GPU toggle)
├── run_tests.py           # Simple runner (interactive prompt for models)
├── models.py              # Deprecated (kept for reference)
├── asr.py                 # Deprecated (kept for reference)
├── test_ultravox.py       # Deprecated (use asr_tester.py --models fixie-ai/ultravox-v0_2)
├── config.json            # Reference presets (not required)
├── requirements.txt       # Python dependencies
└── results/               # Results directory (created automatically)
```

## Scaling Strategy

### Phase 1: Development & Testing (Current Machine)

- Start with tiny and small models
- Test framework and accuracy metrics
- Validate with your specific audio data

### Phase 2: Production Testing (Larger Machine)

- Add medium and large models
- Run comprehensive comparisons
- Optimize for your specific use case

### Phase 3: Production Deployment

- Deploy best-performing model
- Set up monitoring and evaluation
- Implement continuous testing

## Tips for Better Results

1. **Audio Quality**: Use high-quality audio (16kHz sample rate recommended)
2. **Ground Truth**: Provide accurate ground truth for meaningful metrics
3. **Model Selection**: Start with small models, scale up based on accuracy needs
4. **Batch Testing**: Test multiple audio files to get better statistics
5. **Language**: Specify language (Whisper) for better accuracy if needed

## Troubleshooting

### Common Issues

1. **CUDA/GPU Issues**: Set `USE_GPU=false` to use CPU
2. **Memory Issues**: Use smaller models or shorter audio files
3. **Model Download**: First run may take time to download models
4. **Audio Format**: Ensure audio is in supported format (WAV, MP3, FLAC, M4A)

### Performance Tips

- Use `openai/whisper-tiny` for fastest testing
- Process audio in chunks for very long files
- Use GPU when available for faster processing
- Save results frequently for long test runs

## Deprecations

The following scripts previously hardcoded models and are now deprecated in favor of free-form workflows:

- `asr.py`
- `models.py`
- `test_ultravox.py`

Use `asr_tester.py`, `run_tests.py`, or the Streamlit app instead.
