import os
import json
from flask import Flask, request, jsonify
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
# We demand strict JSON so your frontend JavaScript won't crash
PROMPT_TEMPLATE = """
You are an expert Indian Corporate Lawyer and Compliance Auditor.
You are reviewing a chunk of a user's contract. 

Here is the User's Contract text:
{user_text}

Here is the relevant Indian Law retrieved from our database:
{retrieved_law}

TASK: Compare the Contract against the Law. Is there a predatory, unfair, or illegal clause?
If NO, output exactly this JSON and nothing else: {{"flagged": false}}

If YES, you MUST output a JSON object with exactly these keys:
"flagged": true,
"flagged_text": "The exact sentence from the user contract that is unfair",
"severity": "High", "Medium", or "Low",
"counsel_mode": "A strict legal explanation citing the retrieved law",
"citizen_mode": "A very simple, 2-sentence explanation for a 10th grader"

Respond ONLY with valid JSON. Do not include markdown formatting or extra text.
"""

# --- 4. The Main API Endpoint ---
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
        # (For testing, we will only do the first 3 chunks to save time. Remove the [:3] later!)
        for i, chunk in enumerate(user_chunks[:3]):
            print(f"Analyzing chunk {i+1}...")
            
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
                # Clean up the output in case the LLM added markdown block quotes
                clean_json = response.strip().strip('```json').strip('```')
                result = json.loads(clean_json)
                if result.get("flagged"):
                    final_report.append(result)
            except json.JSONDecodeError:
                print(f"Failed to parse JSON on chunk {i+1}")
                continue

        # Clean up the temp file
        os.remove(filepath)
        
        return jsonify({"status": "success", "findings": final_report})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- 5. Start the Server ---
if __name__ == '__main__':
    print("\n--- FAIR-SIGN AI SERVER IS RUNNING ---")
    print("Ready to receive contracts for auditing!")
    app.run(host='0.0.0.0', port=5000, debug=False)