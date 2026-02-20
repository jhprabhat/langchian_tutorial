from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

doc1 = Document(
    page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and leadership skills.",
    metadata={"team": "Royal Challengers Bangalore"}
)

doc2 = Document(
    page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and explosive batting.",
    metadata={"team": "Mumbai Indians"}
)

doc3 = Document(
    page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicket-keeping, and leadership are legendary.",
    metadata={"team": "Chennai Super Kings"}
)

doc4 = Document(
    page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his deadly yorkers and accuracy.",
    metadata={"team": "Mumbai Indians"}
)

doc5 = Document(
    page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and match-winning performances stand out.",
    metadata={"team": "Chennai Super Kings"}
)

docs = [doc1, doc2,doc3,doc4,doc5]

vector_store = Chroma(
    embedding_function=OpenAIEmbeddings(),
    persist_directory='my_chroma_db',
    collection_name='sample'
)

# vector_store.add_documents(docs)
# vector_store.get(include=['embeddings','documents','metadatas'])

# print(vector_store.similarity_search_with_score(query="Who among the these are great batsman", k=2))

doc_updated = Document(
    page_content="Virat Kohli is widely regarded as one of the finest modern-day cricketers, known for his exceptional consistency and fitness standards. In the IPL, he has been the face of Royal Challengers Bangalore for years, delivering match-winning performances and setting benchmarks for professionalism and intensity.",
    metadata={"team": "Royal Challengers Bangalore"}
)

vector_store.update_document(document_id='5bda58cd-9534-4fee-8582-64d2dcf20c33',document=doc_updated)
vector_store.get(include=['embeddings','documents','metadatas'])