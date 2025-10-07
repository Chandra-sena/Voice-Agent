# voicebot/views.py

import os
import json
import fitz  # PyMuPDF
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings

# --- 1. RAG KNOWLEDGE BASE SETUP (This runs once when the server starts) ---

PDF_PATH = os.path.join(settings.BASE_DIR, 'voicebot', 'sena_resume.pdf') # <-- PUT YOUR PDF FILENAME HERE
KNOWLEDGE_BASE = []
VECTOR_INDEX = None
EMBEDDING_MODEL = None

def setup_rag_system():
    global KNOWLEDGE_BASE, VECTOR_INDEX, EMBEDDING_MODEL
    
    print("--- Setting up RAG system... ---")
    
    # Load the embedding model
    EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
    
    # --- PDF Processing ---
    print(f"Loading and processing PDF: {PDF_PATH}")
    doc = fitz.open(PDF_PATH)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    doc.close()
    
    # Simple chunking strategy
    text_chunks = [full_text[i:i+1000] for i in range(0, len(full_text), 800)]
    KNOWLEDGE_BASE = text_chunks
    print(f"PDF processed into {len(KNOWLEDGE_BASE)} chunks.")
    
    # --- Vector Indexing ---
    print("Creating vector embeddings for chunks...")
    embeddings = EMBEDDING_MODEL.encode(KNOWLEDGE_BASE, show_progress_bar=True)
    
    embedding_dim = embeddings.shape[1]
    VECTOR_INDEX = faiss.IndexFlatL2(embedding_dim)
    VECTOR_INDEX.add(np.array(embeddings, dtype=np.float32))
    print("--- RAG system setup complete! ---")

# Run the setup function
setup_rag_system()

# --- 2. DJANGO VIEW LOGIC ---

# Configure the Gemini API with your secret key
try:
    genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
except Exception as e:
    print(f"Error: Could not configure Gemini API. Check your API key. Details: {e}")

# The MASTER_PROMPT now provides persona and instructions, but not all the knowledge
MASTER_PROMPT = """
You are an AI assistant that speaks for Chandra Sena in a job interview. Your personality is professional, concise, and insightful. First, use the provided "CONTEXT FROM PDF" to answer the user's question. If the context is not sufficient, then use your general knowledge and the following personal information about Chandra.

Personal Information:
- #1 Superpower: "My #1 superpower is creative problem-solving..."
- Top 3 Growth Areas: Your growth areas are 1. Deepening AI Product and Business Acumen, 2. Specializing in AI Security and Privacy, and 3. Advanced Model and Performance Optimization.
- Coworker Misconception: "I think a common first impression people might have is that I'm very quiet or reserved..."
- Pushing Boundaries: "My approach to pushing my boundaries is to constantly cycle between learning and practical application..."
---
"""

# View to render the main HTML page
def index_view(request):
    return render(request, 'voicebot/index.html')

# API view to handle the AI logic
# In your voicebot/views.py

@csrf_exempt
def ask_ai_view(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            user_question = data.get('question')

            if not user_question:
                return JsonResponse({'error': 'No question provided'}, status=400)

            # --- RAG Retrieval Step ---
            print(f"Searching for context for question: {user_question}")
            question_embedding = EMBEDDING_MODEL.encode([user_question])
            distances, indices = VECTOR_INDEX.search(np.array(question_embedding, dtype=np.float32), k=3) # Get top 3 chunks
            
            retrieved_chunks = [KNOWLEDGE_BASE[i] for i in indices[0]]
            context_from_pdf = "\n---\n".join(retrieved_chunks)
            
            # --- Prompt Assembly ---
            full_prompt = (
                f"{MASTER_PROMPT}\n"
                f"CONTEXT FROM PDF:\n{context_from_pdf}\n\n"
                f"Now, here is the question from the interviewer:\n{user_question}"
            )

            # Call the AI model
            model = genai.GenerativeModel('models/gemini-flash-latest')
            response = model.generate_content(full_prompt)

            # --- FIX: Clean the response text to remove markdown ---
            cleaned_text = response.text.replace('**', '')

            # Return the cleaned text
            return JsonResponse({'answer': cleaned_text})
            
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)
    
    return JsonResponse({'error': 'Only POST method is allowed'}, status=405)