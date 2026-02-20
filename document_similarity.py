from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=300)

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = "Tell me about Rohit Sharma"

documents_embeddings = embedding.embed_documents(documents)

query_embedding = embedding.embed_query(query)

score = cosine_similarity([query_embedding],documents_embeddings)[0]

index,score = sorted(list(enumerate(score)),key=lambda x:x[1])[-1]

print(documents[index])
print("Similarity score is", score)