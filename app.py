from flask import Flask, request, jsonify, render_template
from pymongo import MongoClient
import numpy as np
import faiss
import config
from crawler import crawl_website
from chunker import chunk_text
from embedder import create_embeddings
from retriever import search
import anthropic

app = Flask(__name__)

# MongoDB connection
client = MongoClient(config.MONGO_URI)
db = client[config.DB_NAME]
collection = db[config.COLLECTION_NAME]

# Claude API
claude = anthropic.Anthropic(api_key="ANTHROPIC_API_KEY")


@app.route("/")
def home():
    return render_template("chat.html")


@app.route("/ingest", methods=["POST"])
def ingest():

    url = request.json["url"]

    text = crawl_website(url)

    chunks = chunk_text(text)

    embeddings = create_embeddings(chunks)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings))

    faiss.write_index(index, config.FAISS_INDEX_PATH)

    for chunk in chunks:
        collection.insert_one({"text": chunk})

    return jsonify({"message": "Data ingested successfully"})


@app.route("/chat", methods=["POST"])
def chat():

    question = request.json["question"]

    indexes = search(question)

    context = ""

    for i in indexes:

        doc = collection.find().skip(int(i)).limit(1)[0]

        context += doc["text"] + "\n"

    response = claude.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=500,
        messages=[
            {
                "role": "user",
                "content": f"""
Answer the question using the context below.

Context:
{context}

Question:
{question}
"""
            }
        ],
    )

    answer = response.content[0].text

    return jsonify({"answer": answer})


if __name__ == "__main__":
    app.run(debug=True)