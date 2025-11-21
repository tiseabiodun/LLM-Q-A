import string
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables from .env file
load_dotenv()

def init_gemini_client():
    """Initialize Google Gemini API client"""
    # Try to get API key from environment variable
    api_key = os.getenv("GEMINI_API_KEY")
    
    # If not found, ask user to input it
    if not api_key:
        print("⚠️  GEMINI_API_KEY not found in environment variables")
        api_key = input("Please enter your Gemini API key: ").strip()
        
        if not api_key:
            raise ValueError("API key is required to run this application")
    
    # Configure Gemini
    genai.configure(api_key=api_key)
    
    # Initialize model
    model = genai.GenerativeModel('gemini-pro')
    
    return model

def preprocess_text(text):
    """
    Basic text preprocessing:
    - Lowercase conversion
    - Punctuation removal
    - Tokenization
    """
    # Store original text
    original = text
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Tokenization (split into words)
    tokens = text.split()
    
    # Join back into cleaned text
    cleaned_text = ' '.join(tokens)
    
    return {
        'original': original,
        'cleaned': cleaned_text,
        'tokens': tokens
    }

def query_gemini(model, question):
    """Send question to Gemini API and get response"""
    try:
        # Generate response
        response = model.generate_content(question)
        
        # Return the text response
        return response.text
    
    except Exception as e:
        return f"Error querying Gemini: {str(e)}"

def main():
    """Main CLI application loop"""
    print("="*70)
    print(" 🤖 LLM Question-Answering System - CLI (Powered by Google Gemini)")
    print("="*70)
    print()
    
    try:
        # Initialize Gemini client
        print("Initializing Gemini API...")
        model = init_gemini_client()
        print("✓ Gemini API initialized successfully!\n")
    except Exception as e:
        print(f"❌ Error initializing Gemini: {str(e)}")
        print("\nPlease make sure you have:")
        print("1. Created a .env file in the project directory")
        print("2. Added your API key: GEMINI_API_KEY=your_key_here")
        print("3. Or set the GEMINI_API_KEY environment variable")
        return
    
    while True:
        # Get user question
        print("-" * 70)
        question = input("\n📝 Enter your question (or 'quit' to exit): ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Thank you for using the Q&A system. Goodbye!")
            break
        
        if not question:
            print("⚠️  Please enter a valid question.")
            continue
        
        # Preprocess the question
        print("\n[🔄 Processing...]")
        processed = preprocess_text(question)
        
        print(f"\n📌 Original Question: {processed['original']}")
        print(f"🔤 Preprocessed: {processed['cleaned']}")
        print(f"🏷️  Tokens ({len(processed['tokens'])}): {processed['tokens'][:10]}{'...' if len(processed['tokens']) > 10 else ''}")
        
        # Query Gemini
        print("\n[🤖 Querying Gemini API...]")
        answer = query_gemini(model, question)
        
        # Display answer
        print("\n" + "="*70)
        print("💡 ANSWER:")
        print("="*70)
        print(answer)
        print("="*70)

if __name__ == "__main__":
    main()