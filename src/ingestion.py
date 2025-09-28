from unstract.llmwhisperer import LLMWhispererClientV2
from unstract.llmwhisperer.client_v2 import LLMWhispererClientException
import os
import bs4
from langchain import hub
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, StateGraph
from typing_extensions import List, TypedDict
import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,            
)

class ingestion():
    def __init__(self):
        self.whisper_client = LLMWhispererClientV2(base_url="https://llmwhisperer-api.us-central.unstract.com/api/v2", api_key="")
        self.chroma_client = chromadb.PersistentClient(path = "/home/sid/Documents/CLM/VECTOR_DB")
        self.ollama_ef = OllamaEmbeddingFunction(
            url="http://localhost:11434",
            model_name="snowflake-arctic-embed2:latest",
        )

    def chunk_data(self, path):
        files = os.listdir(path)
        directory = []
        for file in files:
            directory.append(path + file)

        extracted_data : list = list()
        for path in directory:
            whisper = self.whisper_client.whisper(
                file_path=path, 
                wait_for_completion=True,
                wait_timeout=200
            )
            extracted_data.append({'data' : whisper['extraction']['result_text'], 'metadata' : {'file_name' : os.path.splitext(os.path.basename(directory[0]))[0], 'total_pages' : whisper['extraction']['whisper_metadata']['total_page_count']}})

        source_docs:list[Document] = list()
        for doc in extracted_data:
            doc_content = doc['data'].split('<<<')

            if len(doc_content) > 1:
                for i in range(len(doc_content)-1):
                    source_docs.append({'page_content':doc_content[i], 'metadata':{'file_name': doc['metadata']['file_name'], 'total_pages' : doc['metadata']['total_pages'], 'page_number': i+1}})
            else:
                source_docs.append({'page_content':doc_content[0], 'metadata':{'file_name' : doc['metadata']['file_name'], 'total_pages' : doc['metadata']['total_pages'], 'page_number' : 1}})
        return source_docs
    
    def data_embedder(self, chunks):
        collection = self.chroma_client.get_or_create_collection(name="CustomCollection", embedding_function=self.ollama_ef)
        collection.upsert(
            ids=[f"{hash(ids['page_content'])}" for ids in chunks],
            documents=[data['page_content'] for data in chunks],
            metadatas=[metadata['metadata'] for metadata in chunks]
        )

if __name__ == "__main__":
    path = "/home/sid/Documents/CLM/documents/"
    db_update = ingestion()
    db_update.data_embedder(db_update.chunk_data(path))