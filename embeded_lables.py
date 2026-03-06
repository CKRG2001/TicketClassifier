import os
import faiss
import numpy as np
from Data.defined_labels import labels
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# loading enviroment variables from .env file
load_dotenv()


embedding_model = os.getenv("embedding_model")
model = SentenceTransformer(embedding_model)
encoded_labels = model.encode(labels)

# Create a vector index with the same size as the number of labels
dimension = encoded_labels.shape[1]
# Creating a faiss index for encoded labels
# IndexFlatL2 is a simple index that uses L2 distance to get cosine similarity for different vectors
index = faiss.IndexFlatL2(dimension)

# adding the embeded labels to the index
index.add(encoded_labels)
# index.ntotal


# Creating a faiss file to store the embeddings
faiss.write_index(index, "embedded_labels.faiss")
