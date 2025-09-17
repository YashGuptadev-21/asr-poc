#!/usr/bin/env python3
"""
Simple test runner for ASR models
"""

import os
import sys
from asr_tester import ASRTester


def main():
    """Run ASR tests with user-provided models"""
    
    # Check if audio file exists
    audio_path = "temp.wav"
    if not os.path.exists(audio_path):
        audio_path = "audio_sample.wav"
        if not os.path.exists(audio_path):
            print("❌ No audio file found. Please provide 'temp.wav' or 'audio_sample.wav'")
            return
    
    print(f"🎵 Using audio file: {audio_path}")
    
    # Example ground truth (you can modify this)
    ground_truth = """
    If you want to change the world, start off by making your bed. 
    If you make your bed every morning, you will have accomplished the first task of the day. 
    It will give you a small sense of pride, and it will encourage you to do another task, 
    and another, and another.
    """.strip()
    
    # Initialize tester
    tester = ASRTester()
    
    print("\n" + "="*60)
    print("ASR MODEL TESTING POC")
    print("="*60)
    
    # Prompt for models
    print("\nEnter one or more model IDs or known keys (space/comma separated). Examples:")
    print("  openai/whisper-small facebook/wav2vec2-base-960h")
    print("  fixie-ai/ultravox-v0_2")
    user_input = input("Models: ").strip()
    if "," in user_input:
        model_list = [m.strip() for m in user_input.split(",") if m.strip()]
    else:
        model_list = [m.strip() for m in user_input.split() if m.strip()]
    
    if not model_list:
        print("❌ No models provided. Exiting.")
        return
    
    # Run tests
    results = tester.test_models(model_list, audio_path, ground_truth)
    tester.print_comparison(results)
    
    # Save results
    tester.save_results(results, "asr_poc_test")
    
    print(f"\n✅ Testing completed!")
    print(f"📊 Tested {len(results)} models")
    print(f"💾 Results saved to 'results/' directory")
    
    # Show best performing model
    successful_results = [r for r in results if not r.error_message and r.wer is not None]
    if successful_results:
        best_model = min(successful_results, key=lambda x: x.wer)
        print(f"\n🏆 Best performing model: {best_model.model_name}")
        print(f"   WER: {best_model.wer:.4f}")
        print(f"   Processing time: {best_model.processing_time:.2f}s")


if __name__ == "__main__":
    main()
