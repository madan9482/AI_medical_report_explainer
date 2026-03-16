#!/usr/bin/env python3
"""
Simple test script to verify Mistral API integration
"""

import os
from src.llm_integration import GrooveLLM

def test_mistral_api():
    """Test Mistral API connection"""
    print("🧪 Testing Mistral API connection...")
    
    # Check API key
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        print("❌ MISTRAL_API_KEY not set")
        return False
    
    print(f"✅ API key found: {api_key[:20]}...")
    
    # Test API call
    llm = GrooveLLM()
    
    test_prompt = "Explain what hypertension means in simple terms."
    
    print("📤 Sending test request...")
    response = llm.generate_response(test_prompt, max_tokens=200)
    
    if response.startswith("Error:"):
        print(f"❌ API test failed: {response}")
        return False
    else:
        print("✅ API test successful!")
        print(f"📝 Response: {response[:100]}...")
        return True

if __name__ == "__main__":
    success = test_mistral_api()
    if success:
        print("\n🎉 GROQ API is working correctly!")
    else:
        print("\n💥 GROQ API test failed!") 