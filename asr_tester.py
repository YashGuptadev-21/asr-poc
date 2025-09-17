#!/usr/bin/env python3
"""
ASR Model Testing Framework
A comprehensive tool for testing and comparing ASR model accuracy
"""

import os
import json
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

from transformers import pipeline
from jiwer import wer, cer, wil
import pandas as pd


@dataclass
class ModelConfig:
    """Configuration for an ASR model"""
    name: str
    model_id: str
    model_type: str  # 'whisper', 'wav2vec2', 'ultravox', 'other'
    size_category: str  # 'tiny', 'small', 'medium', 'large', 'xlarge', 'unknown'
    return_timestamps: bool = True
    language: Optional[str] = None  # None for auto-detect, 'en' for English, etc.


@dataclass
class TestResult:
    """Results from testing a single model"""
    model_name: str
    model_id: str
    transcription: str
    processing_time: float
    wer: Optional[float] = None
    cer: Optional[float] = None
    wil: Optional[float] = None
    error_message: Optional[str] = None


class ASRTester:
    """Main class for testing ASR models"""
    
    def __init__(self, results_dir: str = "results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        
        # Define model configurations (kept for convenience but not required)
        self.model_configs = {
            # Tiny models (fastest, least accurate)
            "whisper-tiny": ModelConfig(
                name="Whisper Tiny",
                model_id="openai/whisper-tiny",
                model_type="whisper",
                size_category="tiny"
            ),
            
            # Small models (good balance)
            "whisper-small": ModelConfig(
                name="Whisper Small",
                model_id="openai/whisper-small",
                model_type="whisper",
                size_category="small"
            ),
            "whisper-base": ModelConfig(
                name="Whisper Base",
                model_id="openai/whisper-base",
                model_type="whisper",
                size_category="small"
            ),
            
            # Medium models
            "whisper-medium": ModelConfig(
                name="Whisper Medium",
                model_id="openai/whisper-medium",
                model_type="whisper",
                size_category="medium"
            ),
            
            # Large models (more accurate, slower)
            "whisper-large": ModelConfig(
                name="Whisper Large",
                model_id="openai/whisper-large-v2",
                model_type="whisper",
                size_category="large"
            ),
            
            # Wav2Vec2 models (different architecture)
            "wav2vec2-base": ModelConfig(
                name="Wav2Vec2 Base",
                model_id="facebook/wav2vec2-base-960h",
                model_type="wav2vec2",
                size_category="small",
                return_timestamps=False
            ),
            "wav2vec2-large": ModelConfig(
                name="Wav2Vec2 Large",
                model_id="facebook/wav2vec2-large-960h",
                model_type="wav2vec2",
                size_category="large",
                return_timestamps=False
            ),
            
            # Ultravox.ai models
            "ultravox-v0_2": ModelConfig(
                name="Ultravox v0.2",
                model_id="fixie-ai/ultravox-v0_2",
                model_type="ultravox",
                size_category="medium",
                return_timestamps=False
            ),
        }
    
    def get_models_by_size(self, size_categories: List[str]) -> List[ModelConfig]:
        """Get models filtered by size categories"""
        return [
            config for config in self.model_configs.values()
            if config.size_category in size_categories
        ]
    
    def build_config_from_model_id(self, model_id: str) -> ModelConfig:
        """Infer a ModelConfig from a free-form model_id string."""
        lower_id = model_id.lower()
        if "whisper" in lower_id:
            model_type = "whisper"
            size_category = "unknown"
            name = f"Whisper ({model_id})"
            return_timestamps = True
        elif "wav2vec" in lower_id:
            model_type = "wav2vec2"
            size_category = "unknown"
            name = f"Wav2Vec2 ({model_id})"
            return_timestamps = False
        elif "ultravox" in lower_id or "fixie-ai/ultravox" in lower_id:
            model_type = "ultravox"
            size_category = "unknown"
            name = f"Ultravox ({model_id})"
            return_timestamps = False
        else:
            model_type = "other"
            size_category = "unknown"
            name = f"Model ({model_id})"
            return_timestamps = False
        return ModelConfig(
            name=name,
            model_id=model_id,
            model_type=model_type,
            size_category=size_category,
            return_timestamps=return_timestamps
        )
    
    def test_single_model(self, config: ModelConfig, audio_path: str, 
                         ground_truth: Optional[str] = None) -> TestResult:
        """Test a single model on the given audio file"""
        print(f"\n{'='*60}")
        print(f"Testing: {config.name} ({config.model_id})")
        print(f"Size: {config.size_category}")
        print(f"{'='*60}")
        
        start_time = time.time()
        
        try:
            # Initialize pipeline
            if config.model_type == "ultravox":
                # Ultravox requires trust_remote_code=True
                asr = pipeline(
                    "automatic-speech-recognition", 
                    model=config.model_id,
                    trust_remote_code=True,
                    device=0 if os.getenv("USE_GPU", "true").lower() == "true" else -1
                )
            else:
                asr = pipeline(
                    "automatic-speech-recognition", 
                    model=config.model_id,
                    device=0 if os.getenv("USE_GPU", "true").lower() == "true" else -1
                )
            
            # Run inference
            if config.model_type == "wav2vec2":
                # Wav2Vec2 doesn't support return_timestamps=True
                result = asr(audio_path)
            elif config.model_type == "ultravox":
                # Ultravox models require special handling
                import librosa
                audio, sr = librosa.load(audio_path, sr=16000)
                result = asr({'audio': audio, 'prompt': '<|audio|>', 'sampling_rate': sr}, max_new_tokens=1000)
            elif config.model_type == "whisper":
                # Whisper models
                kwargs = {}
                if config.return_timestamps:
                    kwargs["return_timestamps"] = True
                if config.language:
                    kwargs["language"] = config.language
                result = asr(audio_path, **kwargs)
            else:
                # Generic models
                result = asr(audio_path)
            
            processing_time = time.time() - start_time
            transcription = result["text"]
            
            # Calculate metrics if ground truth provided
            wer_score = cer_score = wil_score = None
            if ground_truth:
                wer_score = wer(ground_truth, transcription)
                cer_score = cer(ground_truth, transcription)
                wil_score = wil(ground_truth, transcription)
            
            return TestResult(
                model_name=config.name,
                model_id=config.model_id,
                transcription=transcription,
                processing_time=processing_time,
                wer=wer_score,
                cer=cer_score,
                wil=wil_score
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            return TestResult(
                model_name=config.name,
                model_id=config.model_id,
                transcription="",
                processing_time=processing_time,
                error_message=str(e)
            )
    
    def test_models(self, model_keys: List[str], audio_path: str, 
                   ground_truth: Optional[str] = None) -> List[TestResult]:
        """Test multiple models. Accepts either known config keys or raw model IDs."""
        results = []
        
        for model_key in model_keys:
            if model_key in self.model_configs:
                config = self.model_configs[model_key]
            else:
                # Treat the string as a raw model id
                config = self.build_config_from_model_id(model_key)
            result = self.test_single_model(config, audio_path, ground_truth)
            results.append(result)
            
            # Print result summary
            if result.error_message:
                print(f"❌ Error: {result.error_message}")
            else:
                print(f"✅ Completed in {result.processing_time:.2f}s")
                if ground_truth:
                    print(f"   WER: {result.wer:.4f}")
                    print(f"   CER: {result.cer:.4f}")
                    print(f"   WIL: {result.wil:.4f}")
        
        return results
    
    def save_results(self, results: List[TestResult], filename: str = None):
        """Save results to JSON and CSV"""
        if not filename:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"asr_results_{timestamp}"
        
        # Save as JSON
        json_path = self.results_dir / f"{filename}.json"
        with open(json_path, 'w') as f:
            json.dump([
                {
                    "model_name": r.model_name,
                    "model_id": r.model_id,
                    "transcription": r.transcription,
                    "processing_time": r.processing_time,
                    "wer": r.wer,
                    "cer": r.cer,
                    "wil": r.wil,
                    "error_message": r.error_message
                } for r in results
            ], f, indent=2)
        
        # Save as CSV
        csv_path = self.results_dir / f"{filename}.csv"
        df = pd.DataFrame([
            {
                "model_name": r.model_name,
                "model_id": r.model_id,
                "transcription": r.transcription,
                "processing_time": r.processing_time,
                "wer": r.wer,
                "cer": r.cer,
                "wil": r.wil,
                "error": r.error_message
            } for r in results
        ])
        df.to_csv(csv_path, index=False)
        
        print(f"\n📊 Results saved to:")
        print(f"   JSON: {json_path}")
        print(f"   CSV:  {csv_path}")
    
    def print_comparison(self, results: List[TestResult]):
        """Print a comparison table of results"""
        print(f"\n{'='*100}")
        print("MODEL COMPARISON")
        print(f"{'='*100}")
        
        # Filter successful results
        successful_results = [r for r in results if not r.error_message]
        
        if not successful_results:
            print("No successful results to compare.")
            return
        
        # Create comparison table
        print(f"{'Model':<20} {'Time(s)':<8} {'WER':<8} {'CER':<8} {'WIL':<8} {'Status'}")
        print("-" * 100)
        
        for result in successful_results:
            status = "✅" if not result.error_message else "❌"
            wer_str = f"{result.wer:.4f}" if result.wer is not None else "N/A"
            cer_str = f"{result.cer:.4f}" if result.cer is not None else "N/A"
            wil_str = f"{result.wil:.4f}" if result.wil is not None else "N/A"
            
            print(f"{result.model_name:<20} {result.processing_time:<8.2f} {wer_str:<8} {cer_str:<8} {wil_str:<8} {status}")


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="ASR Model Testing Framework")
    parser.add_argument("audio_path", help="Path to audio file")
    parser.add_argument("--ground-truth", help="Ground truth transcription")
    parser.add_argument("--models", nargs="+", help="Specific models to test (model IDs or known keys)")
    parser.add_argument("--size", choices=["tiny", "small", "medium", "large"], 
                       default="small", help="[Deprecated] Model size category (use --models instead)")
    parser.add_argument("--all", action="store_true", help="[Deprecated] Test all available models")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU usage")
    
    args = parser.parse_args()
    
    # Set environment variables
    if args.no_gpu:
        os.environ["USE_GPU"] = "false"
    
    # Initialize tester
    tester = ASRTester()
    
    # Determine which models to test
    if args.models:
        model_keys = args.models
    else:
        # Interactive prompt for model IDs
        print("No --models provided. Enter model IDs (space or comma separated). Examples:")
        print("  openai/whisper-small facebook/wav2vec2-base-960h")
        print("  fixie-ai/ultravox-v0_2")
        user_input = input("Models: ").strip()
        if "," in user_input:
            model_keys = [m.strip() for m in user_input.split(",") if m.strip()]
        else:
            model_keys = [m.strip() for m in user_input.split() if m.strip()]
    
    print(f"🎯 Testing {len(model_keys)} models on: {args.audio_path}")
    if args.ground_truth:
        print(f"📝 Ground truth provided for accuracy calculation")
    
    # Run tests
    results = tester.test_models(model_keys, args.audio_path, args.ground_truth)
    
    # Print comparison
    tester.print_comparison(results)
    
    # Save results
    tester.save_results(results)


if __name__ == "__main__":
    main()
