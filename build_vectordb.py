import re                      
from pathlib import Path        
import chromadb   
from google import genai             
from sentence_transformers import SentenceTransformer 
file_path = Path(__file__).parent / "03_engineering_knowledge_corpus.txt"
text = file_path.read_text(encoding="utf-8")

pattern = r"^=== DOCUMENT ID:\s*(.*?)\s*===$"
matches = list(re.finditer(pattern, text, re.MULTILINE))
if not matches:
    raise ValueError("No document IDs found!")

chunks, ids, metadatas = [], [], []


# First, preserve the introductory information before the first document ID.
# This contains important information about the corpus itself.

notice = text[:matches[0].start()].strip()

if notice:
    chunks.append(notice)
    ids.append("CORPUS-NOTICE")
    metadatas.append({"type": "corpus_notice"})


# Extract each individual document using its starting position and the starting position of the next document.

for i, match in enumerate(matches):
    start = match.end()
    end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
    doc_id = match.group(1).strip()
    content = text[start:end].strip()
    chunks.append(f"Document ID: {doc_id}\n{content}")
    ids.append(doc_id)


    # ----------------------------------------------
    # METADATA EXTRACTION
    # ---------------------------------------------
    metadata = {"document_id": doc_id}
    for line in content.splitlines():

        if ":" in line:

            key, value = line.split(":", 1)
            key, value = key.strip(), value.strip()
            if key in ["Equipment family", "Document category"]:
                metadata[key.lower().replace(" ", "_")] = value
    metadatas.append(metadata)


print("Total chunks:", len(chunks))


# ==================================================
# STEP 3: LOAD THE HUGGING FACE EMBEDDING MODEL
# ==================================================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ==================================================
# STEP 4: GENERATE EMBEDDINGS
# ==================================================

embeddings = model.encode(
    chunks,
    normalize_embeddings=True
)
print("Chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)


# ==================================================
# STEP 5: STORE EVERYTHING IN CHROMADB
# ==================================================
client = chromadb.PersistentClient(
    path="./chroma_db"
)
collection = client.get_or_create_collection(
    name="engineering_knowledge",
    metadata={"hnsw:space": "cosine"}
)

collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)


# ==================================================
# STEP 6: VERIFY THE DATABASE
# ==================================================
print("Documents stored:", collection.count())
sample = collection.get(
    ids=["REF-CNC-TROUBLESHOOTING-GUIDANCE"],
    include=["documents", "metadatas"]
)
print("\nSample document ID:", sample["ids"][0])
print("Metadata:", sample["metadatas"][0])
print("Content:", sample["documents"][0])
print("\nRAG indexing completed!")

# ==================================================
# STEP 7: QUERY EMBEDDING AND DOCUMENT RETRIEVAL
# ==================================================

query = """
CNC machine showing increasing vibration and temperature.
Find relevant troubleshooting and inspection procedures.
"""
query_embedding = model.encode(
    [query],
    normalize_embeddings=True
)
results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=3,
    where={"equipment_family": "CNC"}
)
print("\nRetrieved Documents:")

for i in range(len(results["ids"][0])):

    print("\nDocument ID:", results["ids"][0][i])
    print("Distance:", results["distances"][0][i])
    print("Content:", results["documents"][0][i])

# ==========================================
# STEP 8: GENERATE MAINTENANCE ANALYSIS USING GEMINI
# ==========================================

client = genai.Client()
retrieved_docs = results["documents"][0]
retrieved_ids = results["ids"][0]
context = ""

for doc_id, doc in zip(retrieved_ids, retrieved_docs):
    context += f"\nDocument ID: {doc_id}\n{doc}\n"
    context += "\n-------------------------\n"

notice_result = collection.get(
    ids=["CORPUS-NOTICE"],
    include=["documents"]
)

if notice_result["documents"]:
    context += "\nCORPUS NOTICE:\n"
    context += notice_result["documents"][0]
prompt = f"""
Machine symptoms:
{query}

Retrieved engineering knowledge:
{context}

Based on the provided information, generate a maintenance analysis.

Include:
1. Possible causes of the symptoms.
2. Relevant component or equipment issues.
3. Recommended inspection steps.
4. Suggested maintenance priority.
5. Any missing information needed for a better diagnosis.

Instructions:
- Use the retrieved documents as your primary source.
- Do not invent technical specifications or procedures.
- Clearly distinguish possible causes from confirmed faults.
- If the retrieved information is insufficient, say so.
- The corpus contains fictional examples and is not certified
  safety guidance. Require qualified human review.
"""

response = client.interactions.create(
    model="gemini-4-hydrogen",
    input=prompt,
    generation_config={
        "temperature": 0.2,
        "max_output_tokens": 700,
        "thinking_level": "low"
    }
)
print("\n========== GEMINI MAINTENANCE ANALYSIS ==========\n")
print(response.output_text)