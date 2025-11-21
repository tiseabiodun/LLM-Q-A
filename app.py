"""
LLM Question-Answering Web GUI Application using Google Gemini
Author: Abiodun Oluwatise
Matric No: 22CG031802
"""

from flask import Flask, render_template, request, jsonify
import os
import string
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Initialize Gemini
def init_gemini():
    """Initialize Gemini API"""
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment variables")
    
    genai.configure(api_key=api_key)
    return genai.GenerativeModel('gemini-pro')

# Global model instance
try:
    gemini_model = init_gemini()
    print("✓ Gemini API initialized successfully!")
except Exception as e:
    print(f"❌ Error initializing Gemini: {str(e)}")
    gemini_model = None

def preprocess_text(text):
    """Preprocess input text"""
    # Store original
    original = text
    
    # Convert to lowercase
    text_lower = text.lower()
    
    # Remove punctuation
    text_clean = text_lower.translate(str.maketrans('', '', string.punctuation))
    
    # Tokenization
    tokens = text_clean.split()
    
    # Join back
    cleaned_text = ' '.join(tokens)
    
    return {
        'original': original,
        'cleaned': cleaned_text,
        'tokens': tokens
    }

def query_gemini(question):
    """Query Gemini API"""
    try:
        if not gemini_model:
            return "Error: Gemini API not initialized. Please check your API key."
        
        response = gemini_model.generate_content(question)
        return response.text
    
    except Exception as e:
        return f"Error querying Gemini: {str(e)}"

@app.route('/')
def home():
    """Render home page"""
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
    """Handle question submission"""
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        
        if not question:
            return jsonify({'error': 'Please enter a question'}), 400
        
        # Preprocess
        processed = preprocess_text(question)
        
        # Query Gemini
        answer = query_gemini(question)
        
        return jsonify({
            'original_question': processed['original'],
            'processed_question': processed['cleaned'],
            'tokens': processed['tokens'][:15],  # Limit tokens shown
            'answer': answer
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'gemini_initialized': gemini_model is not None
    })

if __name__ == '__main__':
    # Check if API key is set
    if not os.getenv("GEMINI_API_KEY"):
        print("\n" + "="*70)
        print("⚠️  WARNING: GEMINI_API_KEY not found!")
        print("="*70)
        print("Please create a .env file with:")
        print("GEMINI_API_KEY=your_api_key_here")
        print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)