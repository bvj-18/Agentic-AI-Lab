import os
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types
from google.genai.errors import APIError
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Map GOOGLE_API_KEY to GEMINI_API_KEY if needed by the google-genai SDK
if 'GOOGLE_API_KEY' in os.environ and 'GEMINI_API_KEY' not in os.environ:
    os.environ['GEMINI_API_KEY'] = os.environ['GOOGLE_API_KEY']

app = Flask(__name__)

# Initialize GenAI Client
client = None
try:
    client = genai.Client()
except Exception as e:
    print(f"Error initializing Google GenAI Client: {e}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    if not client:
        return jsonify({"error": "Google GenAI Client is not initialized. Please check your API key."}), 500
        
    data = request.json or {}
    message = data.get('message')
    history = data.get('history', [])
    model = data.get('model', 'gemini-3.5-flash')
    temperature = data.get('temperature', 1.0)
    system_instruction = data.get('system_instruction', '')
    max_output_tokens = data.get('max_output_tokens')

    if not message:
        return jsonify({"error": "Message is required."}), 400

    try:
        # Convert temperature and max_output_tokens
        try:
            temp_val = float(temperature)
        except (ValueError, TypeError):
            temp_val = 1.0

        try:
            tokens_val = int(max_output_tokens) if max_output_tokens else None
        except (ValueError, TypeError):
            tokens_val = None

        # Build contents history
        contents = []
        for turn in history:
            role = turn.get('role')
            text = turn.get('text')
            # Normalize role to user/model
            if role == 'assistant':
                role = 'model'
            if role in ['user', 'model'] and text:
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=text)]
                    )
                )

        # Append the new user message to contents
        contents.append(
            types.Content(
                role='user',
                parts=[types.Part.from_text(text=message)]
            )
        )

        # Build configuration
        config_kwargs = {}
        if temp_val is not None:
            config_kwargs["temperature"] = temp_val
        if tokens_val is not None:
            config_kwargs["max_output_tokens"] = tokens_val
        if system_instruction and system_instruction.strip():
            config_kwargs["system_instruction"] = system_instruction.strip()

        config = types.GenerateContentConfig(**config_kwargs)

        # Generate response using client
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config
        )

        # Extract text response
        response_text = response.text or ""

        return jsonify({
            "response": response_text,
            "model": model
        })

    except APIError as e:
        print(f"API Error during generate_content: {e}")
        return jsonify({"error": f"Gemini API error: {e.message}"}), 500
    except Exception as e:
        print(f"Unexpected error: {e}")
        return jsonify({"error": f"An unexpected error occurred: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
