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

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
llm = Ollama(model="qwen2.5:7b")

# --- 3. Define the Precise & Aggressive Prompt ---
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

# --- 4. Define Routes ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/audit', methods=['POST'])
def audit_contract():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        loader = PyPDFLoader(filepath)
        user_pages = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        user_chunks = text_splitter.split_documents(user_pages)
        
        final_report = []

        print(f"Auditing {len(user_chunks)} chunks from the uploaded contract...")

        for i, chunk in enumerate(user_chunks):
            print(f"Analyzing chunk {i+1}/{len(user_chunks)}...")
            
            # Find the top 5 most relevant Indian Laws
            docs = db.similarity_search(chunk.page_content, k=5)
            retrieved_law = "\n".join([doc.page_content for doc in docs])
            
            # Debugger: See what the AI is reading in the terminal
            print(f"\n[DEBUG] AI is reading this law for chunk {i+1}:")
            print(retrieved_law[:200] + "...\n")
            
            prompt = PROMPT_TEMPLATE.format(
                user_text=chunk.page_content, 
                retrieved_law=retrieved_law
            )
            
            response = llm.invoke(prompt)
            
            try:
                clean_json = response.strip().strip('`').replace('json\n', '', 1).strip()
                result = json.loads(clean_json)
                
                if result.get("flagged"):
                    final_report.append(result)
            except json.JSONDecodeError:
                print(f"Failed to parse JSON on chunk {i+1}. Skipping.")
                continue

        if os.path.exists(filepath):
            os.remove(filepath)
        
        return jsonify({"status": "success", "findings": final_report})

    except Exception as e:
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({"error": str(e)}), 500

# --- 5. Start the Server ---
if __name__ == '__main__':
    print("\n--- FAIR-SIGN AI SERVER IS RUNNING ---")
    print("Open your browser and go to: http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)