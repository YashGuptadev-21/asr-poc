# ASR Model Testing POC

A comprehensive framework for testing and comparing Automatic Speech Recognition (ASR) models. This POC is designed to start with smaller, faster models and scale up to larger, more accurate models as needed.

## Features

- 🚀 **Multiple Model Support**: Test various Whisper, Wav2Vec2, and Ultravox.ai models
- 📊 **Comprehensive Metrics**: WER, CER, WIL accuracy measurements
- ⚡ **Scalable Design**: Start with tiny models, scale to large ones
- 🎯 **Easy Configuration**: Pre-configured test suites for different scenarios
- 📈 **Results Export**: Save results in JSON and CSV formats
- 🌐 **Web Interface**: Streamlit app for interactive testing

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Test with Command Line

```bash
# Quick test with tiny models
python asr_tester.py temp.wav --size tiny --ground-truth "Your ground truth text here"

# Test specific models
python asr_tester.py temp.wav --models whisper-tiny whisper-small --ground-truth "Your text"

# Test all available models (use with caution on smaller machines)
python asr_tester.py temp.wav --all --ground-truth "Your text"
```

### 3. Run the Web Interface

```bash
streamlit run app.py
```

### 4. Use the Simple Test Runner

```bash
python run_tests.py
```

### 5. Test Ultravox.ai Specifically

```bash
python test_ultravox.py
```

## Model Categories

### Tiny Models (Fastest, Least Accurate)

- `whisper-tiny`: ~39M parameters, very fast

### Small Models (Good Balance)

- `whisper-small`: ~244M parameters
- `whisper-base`: ~74M parameters
- `wav2vec2-base`: ~95M parameters

### Medium Models

- `whisper-medium`: ~769M parameters

### Large Models (Most Accurate, Slower)

- `whisper-large`: ~1550M parameters
- `wav2vec2-large`: ~315M parameters

### Ultravox.ai Models (Advanced Voice AI)

- `ultravox-v0_2`: Advanced voice AI with real-time capabilities

## Usage Examples

### Testing Small Models (Recommended for POC)

```python
from asr_tester import ASRTester

tester = ASRTester()

# Test small models only
small_models = ["whisper-tiny", "whisper-small", "whisper-base"]
results = tester.test_models(small_models, "audio.wav", "ground truth text")

# Print comparison
tester.print_comparison(results)

# Save results
tester.save_results(results, "small_models_test")
```

### Testing by Size Category

```python
# Get all small models
small_configs = tester.get_models_by_size(["tiny", "small"])

# Test them
for config in small_configs:
    result = tester.test_single_model(config, "audio.wav", "ground truth")
    print(f"{config.name}: WER = {result.wer:.4f}")
```

## Configuration

### Environment Variables

- `USE_GPU=true/false`: Enable/disable GPU usage (default: true)
- `INCLUDE_HEAVY_MODELS=true/false`: Include large models in default tests
- `GROUND_TRUTH`: Set ground truth text for accuracy calculation

### Model Configuration

Models are configured in `asr_tester.py`. You can easily add new models by extending the `model_configs` dictionary:

```python
"custom-model": ModelConfig(
    name="Custom Model",
    model_id="your/model-id",
    model_type="whisper",  # or "wav2vec2"
    size_category="small",
    return_timestamps=True,
    language="en"  # optional
)
```

## File Structure

```
test-asr-poc/
├── asr_tester.py          # Main testing framework
├── app.py                 # Streamlit web interface
├── run_tests.py           # Simple test runner
├── models.py              # Original models script
├── asr.py                 # Original ASR script
├── config.json            # Configuration file
├── requirements.txt       # Python dependencies
├── README.md              # This file
└── results/               # Results directory (created automatically)
    ├── asr_results_*.json
    └── asr_results_*.csv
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
5. **Language**: Specify language for better accuracy (e.g., `language="en"`)

## Troubleshooting

### Common Issues

1. **CUDA/GPU Issues**: Set `USE_GPU=false` to use CPU
2. **Memory Issues**: Use smaller models or shorter audio files
3. **Model Download**: First run may take time to download models
4. **Audio Format**: Ensure audio is in supported format (WAV, MP3, FLAC, M4A)

### Performance Tips

- Use `whisper-tiny` for fastest testing
- Process audio in chunks for very long files
- Use GPU when available for faster processing
- Save results frequently for long test runs

## Next Steps

1. **Test with your data**: Upload your audio files and test different models
2. **Analyze results**: Compare WER, CER, and processing times
3. **Scale up**: Move to larger machine for comprehensive testing
4. **Optimize**: Choose best model for your specific use case
5. **Deploy**: Integrate chosen model into your production system

## Support

For issues or questions:

1. Check the troubleshooting section above
2. Review the error messages in the console
3. Ensure all dependencies are installed correctly
4. Verify audio file format and quality
