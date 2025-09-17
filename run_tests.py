#!/usr/bin/env python3
"""
Simple test runner for ASR models
"""

import os
import sys
from asr_tester import ASRTester


def main():
    """Run ASR tests with different configurations"""
    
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
    
    # Test 1: Quick test with tiny models
    print("\n🚀 Test 1: Quick Test (Tiny Models)")
    print("-" * 40)
    tiny_models = ["whisper-tiny"]
    results_tiny = tester.test_models(tiny_models, audio_path, ground_truth)
    tester.print_comparison(results_tiny)
    
    # Test 2: Small models test
    print("\n🔍 Test 2: Small Models Test")
    print("-" * 40)
    small_models = ["whisper-tiny", "whisper-small", "whisper-base"]
    results_small = tester.test_models(small_models, audio_path, ground_truth)
    tester.print_comparison(results_small)
    
    # Save results
    all_results = results_tiny + results_small
    tester.save_results(all_results, "asr_poc_test")
    
    print(f"\n✅ Testing completed!")
    print(f"📊 Tested {len(all_results)} models")
    print(f"💾 Results saved to 'results/' directory")
    
    # Show best performing model
    successful_results = [r for r in all_results if not r.error_message and r.wer is not None]
    if successful_results:
        best_model = min(successful_results, key=lambda x: x.wer)
        print(f"\n🏆 Best performing model: {best_model.model_name}")
        print(f"   WER: {best_model.wer:.4f}")
        print(f"   Processing time: {best_model.processing_time:.2f}s")


if __name__ == "__main__":
    main()
