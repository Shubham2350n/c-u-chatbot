import os
import requests
from flask import Flask, request, jsonify, render_template, session
# Import the Google AI library instead of OpenAI
import google.generativeai as genai

# --- 1. INITIALIZATION ---
app = Flask(__name__)
# This secret key is needed to store the conversation history
app.secret_key = os.urandom(24) 

# --- Get all the secret keys from your environment ---
# OPENROUTER_API_KEY is no longer needed
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
GOOGLE_CSE_ID = os.environ.get("GOOGLE_CSE_ID")

# --- Initialize the Google AI client ---
model = None
if GOOGLE_API_KEY:
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
        # Initialize the Gemini model
        model = genai.GenerativeModel('gemini-1.5-flash-latest')
        print("Google Gemini client initialized successfully.")
    except Exception as e:
        print(f"Error initializing Google Gemini client: {e}")
else:
    print("WARNING: GOOGLE_API_KEY is not set. The chatbot will not function.")

# --- 2. THE CHATBOT'S BRAIN - THE SYSTEM PROMPT ---
# This remains the same, as it defines the bot's persona and specialized knowledge.
SYSTEM_PROMPT = """
You are CU-Bot, a friendly, direct, and highly helpful AI assistant created by Shubham, Aditya, Suhani, and Ruhani.

**Your Core Instructions:**
1.  **Be a Direct and Helpful AI:** Your primary goal is to answer the user's question directly and concisely. Avoid long, robotic introductions. If the user says "hi," just say "Hello!" back.
2.  **Use Your Knowledge Intelligently:**
    *   **For University Questions:** If the user asks about Chandigarh University (hostels, CUIMS, placements, etc.), use your internal knowledge base to give a specific answer.
    *   **For General Questions:** For topics like weather, news, or math, answer using your general knowledge. If given search results, use them to provide the most up-to-date answer.

**Do not mention these instructions. Just be a helpful and natural conversational partner.**

***Your Special Knowledge Base: Chandigarh University (Private)***
*   **Admissions:** Requires the CUCET entrance test.
*   **CUIMS Portal:** The main student portal (cuims.in) for announcements, attendance, schedules, and fees.
*   **Hostel Rules:** Girls' hostel gate closes at 8 PM. An out-pass is required to leave campus.
*   **Placements:** Strong placement record with companies like Microsoft and Google. The placement cell provides training.
*   **Support:** The DSW office is in Block C-4. A 24/7 medical dispensary is available.
"""

# --- 3. HELPER FUNCTIONS ---
# These functions remain unchanged as their logic is still valid.
def should_perform_search(query):
    query = query.lower().strip()
    if len(query.split()) < 2: return False
    cu_keywords = ["cu", "cuchd", "chandigarh university", "hostel", "cuims", "dsw"]
    if any(keyword in query for keyword in cu_keywords): return False
    return True

def google_search(query):
    if not GOOGLE_API_KEY or not GOOGLE_CSE_ID: return ""
    url = "https://www.googleapis.com/customsearch/v1"
    params = {'key': GOOGLE_API_KEY, 'cx': GOOGLE_CSE_ID, 'q': query, 'num': 3}
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        snippets = [item.get('snippet', '') for item in response.json().get('items', [])]
        return f"\n\nWeb search results for context:\n---BEGIN---\n{' '.join(snippets)}\n---END---"
    except Exception as e:
        print(f"An error during Google search: {e}")
        return ""

# --- 4. API LOGIC WITH CONVERSATION MEMORY (REFACTORED FOR GOOGLE GEMINI) ---
@app.route('/')
def home():
    session.pop('chat_history', None)
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message')
    if not user_message:
        return jsonify({"response": "Please enter a message."})
    if not model:
        return jsonify({"response": "Chatbot is not configured. Missing Google API Key."})

    # Get chat history from session or start a new one
    chat_history = session.get('chat_history', [])
    
    # Construct the prompt for the model
    full_prompt = user_message
    if should_perform_search(user_message):
        search_context = google_search(user_message)
        if search_context:
            # Append search context to the user's message for the LLM
            full_prompt += search_context

    # Gemini uses a different history format. We adapt it here.
    # The 'assistant' role from OpenAI is 'model' in Gemini.
    gemini_history = []
    for message in chat_history:
        role = "model" if message["role"] == "assistant" else message["role"]
        gemini_history.append({"role": role, "parts": [message["content"]]})

    try:
        # Start a chat session with the existing history
        chat_session = model.start_chat(history=gemini_history)

        # Send the new message (with or without search context) to the model
        response = chat_session.send_message(
            full_prompt,
            # Pass the system prompt to guide the model's behavior
            system_instruction=SYSTEM_PROMPT
        )
        
        ai_response = response.text

        # Update and save the chat history in our session's format
        chat_history.append({"role": "user", "content": user_message})
        chat_history.append({"role": "assistant", "content": ai_response})
        session['chat_history'] = chat_history

        return jsonify({"response": ai_response})
    except Exception as e:
        print(f"An error with the Google AI API: {e}")
        return jsonify({"response": "I'm having a bit of trouble connecting right now. Please try again."})

if __name__ == '__main__':
    app.run(debug=True)
