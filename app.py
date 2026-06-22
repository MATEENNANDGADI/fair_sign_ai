import os
import sys
import json
import subprocess
import threading
import gc
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = './temp_uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- Global Variables ---
is_building = False
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm = Ollama(model="qwen2.5:3b")
db = None

def load_database():
    """Loads or reloads the Chroma database."""
    global db
    if os.path.exists("./chroma_db"):
        db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
        print("[INFO] Successfully connected to ChromaDB.")
    else:
        print("[WARNING] No database found! Please trigger a build.")

# Load DB on startup
print("Waking up the AI...")
load_database()

PROMPT_TEMPLATE = """
You are a PARANOID, AGGRESSIVE Indian Consumer Rights Lawyer. Your sole job is to protect the user from predatory corporations.
You are reviewing a chunk of an employment/business contract. 

Here is the User's Contract text:
{user_text}

Here is the relevant Indian Law retrieved from our database:
{retrieved_law}

TASK: Hunt for any clause that limits the user's rights, imposes unfair financial penalties, restricts their future employment, or gives the company one-sided power.

If the contract text is completely safe and harmless, output exactly this JSON and nothing else: {{"flagged": false}}

If there is EVEN A SLIGHTLY unfair or predatory clause, you MUST output a JSON object with exactly these keys:
"flagged": true,
"flagged_text": "The exact predatory sentence from the user contract",
"severity": "High", "Medium", or "Low",
"violated_rule": "The EXACT Section/Article number and the full Name of the Act (e.g., 'Section 27 of The Indian Contract Act, 1872')",
"counsel_mode": "A strict legal explanation detailing why it violates the law. You MUST end this explanation with a precise citation reference.",
"citizen_mode": "A simple, 2-sentence explanation for a 10th grader explaining the trap. You MUST end this explanation with '(Violates: [Insert Act Name & Section])'."

Respond ONLY with valid JSON. Do not write anything else.
"""

# --- Background Builder Task ---
def run_builder_script():
    global db, is_building
    is_building = True
    
    print("\n--- INITIATING AUTOMATED RAG BUILD ---")
    
    # 1. Release the Windows file lock on the SQLite database
    if db is not None:
        del db
        db = None
        gc.collect() # Force Python to clear memory so Windows releases the file
        print("[INFO] Database lock released.")

    # 2. Trigger the terminal script using sys.executable to stay inside the (venv)
    print("[INFO] Triggering rag_builder.py... Look at this terminal for progress!")
    try:
        # sys.executable forces Windows to use the virtual environment's Python!
        subprocess.run([sys.executable, "rag_builder.py"], check=True)
        print("[INFO] rag_builder.py finished successfully.")
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] The builder script failed: {e}")
    
    # 3. Reconnect the AI to the newly cooked database
    print("[INFO] Reconnecting AI to the new database...")
    load_database()
    
    print("--- AUTOMATED RAG BUILD COMPLETE ---\n")
    is_building = False

# --- Routes ---
@app.route('/')
def home():
    return render_template('index.html')

# Endpoint to trigger the terminal script
@app.route('/api/trigger_build', methods=['POST'])
def trigger_build():
    global is_building
    if is_building:
        return jsonify({"status": "error", "message": "Already building!"}), 400
    
    # Start the build process in the background
    thread = threading.Thread(target=run_builder_script)
    thread.start()
    return jsonify({"status": "success"})

# Endpoint for the UI to check if the terminal is done
@app.route('/api/build_status', methods=['GET'])
def build_status():
    global is_building
    return jsonify({"is_building": is_building})

@app.route('/audit', methods=['POST'])
def audit_contract():
    global is_building
    if is_building:
        return jsonify({"error": "The database is currently being updated. Please wait a moment!"}), 503

    if db is None:
        return jsonify({"error": "No database found. Please sync the database first."}), 400

    if 'file' not in request.files or request.files['file'].filename == '':
        return jsonify({"error": "No file selected"}), 400

    file = request.files['file']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        loader = PyPDFLoader(filepath)
        user_pages = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        user_chunks = text_splitter.split_documents(user_pages)
        
        final_report = []
        print(f"Auditing {len(user_chunks)} chunks...")

        for i, chunk in enumerate(user_chunks):
            docs = db.similarity_search(chunk.page_content, k=5)
            retrieved_law = "\n".join([doc.page_content for doc in docs])
            
            prompt = PROMPT_TEMPLATE.format(user_text=chunk.page_content, retrieved_law=retrieved_law)
            response = llm.invoke(prompt)
            
            try:
                clean_json = response.strip().strip('`').replace('json\n', '', 1).strip()
                result = json.loads(clean_json)
                if result.get("flagged"):
                    final_report.append(result)
            except json.JSONDecodeError:
                continue

        if os.path.exists(filepath):
            os.remove(filepath)
        
        return jsonify({"status": "success", "findings": final_report})

    except Exception as e:
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("\n--- FAIR-SIGN AI SERVER IS RUNNING ---")
    print("Open your browser and go to: http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)