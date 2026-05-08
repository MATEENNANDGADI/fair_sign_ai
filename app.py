import os
import json
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama

# --- 1. Initialize Flask ---
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = './temp_uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- 2. Load the AI Engine and Database ---
print("Waking up the AI and connecting to the Legal Database...")

# Connect to the exact same embedding model used to build the DB
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Connect to your local ChromaDB
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# Connect to your local Qwen 2.5 running in Ollama
llm = Ollama(model="qwen2.5:7b")

# --- 3. Define the Universal Prompt ---
PROMPT_TEMPLATE = """
You are a PARANOID, AGGRESSIVE Indian Consumer Rights Lawyer. Your sole job is to protect the user from predatory corporations.
You are reviewing a chunk of an employment/business contract. 

Here is the User's Contract text:
{user_text}

Here is the relevant Indian Law retrieved from our database:
{retrieved_law}

TASK: Hunt for any clause that limits the user's rights, imposes unfair financial penalties, restricts their future employment (non-competes), or gives the company one-sided power.

If the contract text is completely safe and harmless, output exactly this JSON and nothing else: {{"flagged": false}}

If there is EVEN A SLIGHTLY unfair or predatory clause, you MUST output a JSON object with exactly these keys:
"flagged": true,
"flagged_text": "The exact predatory sentence from the user contract",
"severity": "High", "Medium", or "Low",
"counsel_mode": "A strict legal explanation citing why it violates the retrieved law or public policy",
"citizen_mode": "A simple, 2-sentence explanation for a 10th grader explaining how this traps them"

Respond ONLY with valid JSON. Do not write anything else.
"""

# --- 4. Define Routes ---

# The UI Route
@app.route('/')
def home():
    # This automatically looks inside the 'templates' folder for index.html
    return render_template('index.html')

# The API Route for the AI Scan
@app.route('/audit', methods=['POST'])
def audit_contract():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    # Save the uploaded file temporarily
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        # Load and chunk the user's contract
        loader = PyPDFLoader(filepath)
        user_pages = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        user_chunks = text_splitter.split_documents(user_pages)
        
        final_report = []

        print(f"Auditing {len(user_chunks)} chunks from the uploaded contract...")

        # Loop through the user's contract and audit it
        for i, chunk in enumerate(user_chunks):
            print(f"Analyzing chunk {i+1}/{len(user_chunks)}...")
            
            # 1. RAG SEARCH: Find the top 2 most relevant Indian Laws
            docs = db.similarity_search(chunk.page_content, k=2)
            retrieved_law = "\n".join([doc.page_content for doc in docs])
            
            # 2. Build the Prompt
            prompt = PROMPT_TEMPLATE.format(
                user_text=chunk.page_content, 
                retrieved_law=retrieved_law
            )
            
            # 3. Call Qwen 2.5
            response = llm.invoke(prompt)
            
            # 4. Parse the JSON response
            try:
                # Strip out markdown code blocks if the LLM adds them
                clean_json = response.strip().strip('`').replace('json\n', '', 1).strip()
                result = json.loads(clean_json)
                
                if result.get("flagged"):
                    final_report.append(result)
            except json.JSONDecodeError:
                print(f"Failed to parse JSON on chunk {i+1}. Skipping.")
                continue

        # Clean up the temp file
        if os.path.exists(filepath):
            os.remove(filepath)
        
        return jsonify({"status": "success", "findings": final_report})

    except Exception as e:
        # Ensure cleanup happens even if there's a crash
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({"error": str(e)}), 500

# --- 5. Start the Server ---
if __name__ == '__main__':
    print("\n--- FAIR-SIGN AI SERVER IS RUNNING ---")
    print("Open your browser and go to: http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)