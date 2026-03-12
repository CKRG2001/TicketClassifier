import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, util
from dotenv import load_dotenv
import os
from Data.defined_labels import labels, new_labels

# loading environment variable from .env file
load_dotenv()
embedding_model = os.getenv("embedding_model")
model = SentenceTransformer(embedding_model)

# loading the faiss index for embedded labels
index = faiss.read_index("embedded_labels.faiss")
index.reset()  # resetting the index to remove all the existing labels
# getting the user input
# user_input = input("user input: ")
user_input = "chaitanya"

# encoding the user input
encoded_input = model.encode([user_input], normalize_embeddings=True).astype("float32")

# k = 5
# scores, indices = index.search(encoded_input, k)

score, indice = index.search(encoded_input, 1)

if score[0][0] > 0.8:  # threshold for similarity
    print(f"Label Identified : {labels[indice[0][0]]}")
else:
    new_labels.append(user_input)
    print("new label has been added.")

new_labels
