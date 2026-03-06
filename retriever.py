import faiss
import numpy as np
import config
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(config.MODEL_NAME)


def load_index():

    index = faiss.read_index(config.FAISS_INDEX_PATH)

    return index


def search(question, k=5):

    index = load_index()

    question_embedding = model.encode([question])

    D, I = index.search(np.array(question_embedding), k)

    return I[0]