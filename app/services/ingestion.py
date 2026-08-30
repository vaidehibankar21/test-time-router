
from langchain_community.document_loaders import TextLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
import os

def load_and_chunk(filepath: str = None):
    if filepath is None:
        filepath = os.path.join(settings.DATA_RAW_DIR, "sample.txt")

    loader = TextLoader(filepath, encoding = "utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size = 100, chunk_overlap = 20)

    chunks = splitter.split_documents(docs)

    return [chunk.page_content for chunk in chunks]