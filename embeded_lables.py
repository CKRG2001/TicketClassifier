import os
import faiss
from Data.defined_labels import labels
from database import get_connection
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# loading enviroment variables from .env file
load_dotenv()

conn = get_connection()
cur = conn.cursor()

cur.execute("""
       DROP TABLE IF EXISTS labels;
            
CREATE TABLE labels (
    id SERIAL PRIMARY KEY,
    label_name TEXT
);
""")

for label in labels:
    cur.execute("INSERT INTO labels (label_name) VALUES (%s)", (label,))
conn.commit()

cur.execute("SELECT label_name FROM labels")
feteched_labels = cur.fetchall()
cur.close()
conn.close()

#####################################################
cleaned_labels = []
for i in range(len(feteched_labels)):
    cleaned_labels.append(feteched_labels[i][0])

embedding_model = os.getenv("embedding_model")
model = SentenceTransformer(embedding_model)
encoded_labels = model.encode(cleaned_labels, normalize_embeddings=True).astype(
    "float32"
)

# Create a vector index with the same size as the number of labels
dimension = encoded_labels.shape[1]

# Creating a faiss index for encoded labels
# IndexFlatIP is a simple index that uses Inner Product to get cosine similarity for different vectors
index = faiss.IndexFlatIP(dimension)

# adding the embeded labels to the index
index.add(encoded_labels)
# index.ntotal

# Creating a faiss file to store the embeddings
faiss.write_index(index, "embedded_labels.faiss")
