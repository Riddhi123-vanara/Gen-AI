#!/usr/bin/env python3
"""
Test script to verify all imports from app.py work correctly
"""

def test_imports():
    try:
        print("Testing imports from app.py...")
        
        # Core imports
        import streamlit as st
        print("✅ streamlit imported successfully")
        
        import os
        print("✅ os imported successfully")
        
        # LangChain imports
        from langchain_community.vectorstores import Chroma
        print("✅ langchain_community.vectorstores.Chroma imported successfully")
        
        from langchain_huggingface import HuggingFaceEmbeddings
        print("✅ langchain_huggingface.HuggingFaceEmbeddings imported successfully")
        
        # Environment and image handling
        from dotenv import load_dotenv
        print("✅ python-dotenv imported successfully")
        
        from PIL import Image
        print("✅ PIL (Pillow) imported successfully")
        
        # Google AI
        import google.generativeai as genai
        print("✅ google.generativeai imported successfully")
        
        # Text processing
        from textblob import TextBlob
        print("✅ textblob imported successfully")
        
        from langdetect import detect, DetectorFactory
        print("✅ langdetect imported successfully")
        
        from langdetect.lang_detect_exception import LangDetectException
        print("✅ langdetect exception classes imported successfully")
        
        print("\n🎉 All imports from app.py are working perfectly!")
        print("📦 All required libraries are installed and functional.")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

if __name__ == "__main__":
    success = test_imports()
    if success:
        print("\n✅ Ready to run the Gen AI Customer Service Bot!")
    else:
        print("\n❌ Some imports failed. Please check the requirements.")
