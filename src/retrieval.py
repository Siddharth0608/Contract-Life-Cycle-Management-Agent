import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,            
)

class retrieval():
    def __init__(self):
        self.chroma_client = chromadb.PersistentClient(path = "/home/sid/Documents/CLM/VECTOR_DB")
        self.ollama_ef = OllamaEmbeddingFunction(
            url="http://localhost:11434",
            model_name="snowflake-arctic-embed2:latest",
        )
    def query_database(self, user_query):
        collection = self.chroma_client.get_or_create_collection(name="CustomCollection", embedding_function=self.ollama_ef)
        get_data = collection.query(query_texts=user_query)
        return get_data['documents']