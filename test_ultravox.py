#!/usr/bin/env python3
"""
Test script specifically for Ultravox.ai integration
"""

import os
import sys
from asr_tester import ASRTester


def test_ultravox():
    """Test Ultravox.ai model specifically"""
    
    # Check if audio file exists
    audio_path = "temp.wav"
    if not os.path.exists(audio_path):
        audio_path = "audio_sample.wav"
        if not os.path.exists(audio_path):
            print("❌ No audio file found. Please provide 'temp.wav' or 'audio_sample.wav'")
            return
    
    print(f"🎵 Using audio file: {audio_path}")
    
    # Example ground truth
    ground_truth = """
    If you want to change the world, start off by making your bed. 
    If you make your bed every morning, you will have accomplished the first task of the day. 
    It will give you a small sense of pride, and it will encourage you to do another task, 
    and another, and another.
    """.strip()
    
    # Initialize tester
    tester = ASRTester()
    
    print("\n" + "="*60)
    print("ULTRAVOX.AI MODEL TESTING")
    print("="*60)
    
    # Test Ultravox model
    print("\n🚀 Testing Ultravox v0.2 Model")
    print("-" * 40)
    
    try:
        ultravox_models = ["ultravox-v0_2"]
        results = tester.test_models(ultravox_models, audio_path, ground_truth)
        
        # Print detailed results
        for result in results:
            print(f"\n📊 Results for {result.model_name}:")
            print(f"   Model ID: {result.model_id}")
            print(f"   Processing Time: {result.processing_time:.2f} seconds")
            
            if result.error_message:
                print(f"   ❌ Error: {result.error_message}")
            else:
                print(f"   ✅ Status: Success")
                print(f"   📝 Transcription Length: {len(result.transcription)} characters")
                print(f"   📝 Transcription Preview: {result.transcription[:200]}...")
                
                if result.wer is not None:
                    print(f"   📈 WER: {result.wer:.4f}")
                    print(f"   📈 CER: {result.cer:.4f}")
                    print(f"   📈 WIL: {result.wil:.4f}")
                else:
                    print(f"   📈 Accuracy metrics: Not calculated (no ground truth)")
        
        # Save results
        tester.save_results(results, "ultravox_test")
        print(f"\n💾 Results saved to 'results/' directory")
        
        # Show comparison if we have other models to compare
        print(f"\n🔄 Running comparison with Whisper models...")
        comparison_models = ["whisper-small", "whisper-base"]
        comparison_results = tester.test_models(comparison_models, audio_path, ground_truth)
        
        all_results = results + comparison_results
        tester.print_comparison(all_results)
        
    except Exception as e:
        print(f"❌ Error testing Ultravox: {str(e)}")
        print("\n💡 Troubleshooting tips:")
        print("   1. Make sure you have the latest transformers library: pip install --upgrade transformers")
        print("   2. Check if you have enough GPU memory (Ultravox is a larger model)")
        print("   3. Try running with CPU: USE_GPU=false python test_ultravox.py")
        print("   4. Check your internet connection for model download")


if __name__ == "__main__":
    test_ultravox()
