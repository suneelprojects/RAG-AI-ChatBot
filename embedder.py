from sentence_transformers import SentenceTransformer
import numpy as np
import config

model = SentenceTransformer(config.MODEL_NAME)


def create_embeddings(chunks):

    embeddings = model.encode(chunks)

    return np.array(embeddings)