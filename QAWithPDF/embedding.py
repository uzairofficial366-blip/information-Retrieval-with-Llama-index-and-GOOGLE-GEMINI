from llama_index.core import VectorStoreIndex, Settings
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.gemini import GeminiEmbedding

from QAWithPDF.data_ingestion import load_data
from QAWithPDF.model_api import load_model

import sys
from exception import customexception
from logger import logging


def download_gemini_embedding(model, document):
    """
    Downloads and initializes a Gemini Embedding model for vector embeddings.

    Returns:
    - QueryEngine: A query engine for similarity queries.
    """
    try:
        logging.info("Initializing Gemini embedding model...")

        # initialize embedding model
        gemini_embed_model = GeminiEmbedding(model_name="models/embedding-001")

        # set global settings instead of ServiceContext
        Settings.llm = model
        Settings.embed_model = gemini_embed_model
        Settings.chunk_size = 800
        Settings.chunk_overlap = 20

        logging.info("Building VectorStoreIndex...")
        index = VectorStoreIndex.from_documents(document)

        # persist index if needed
        index.storage_context.persist()

        logging.info("Creating query engine...")
        query_engine = index.as_query_engine()
        return query_engine

    except Exception as e:
        raise customexception(e, sys)
