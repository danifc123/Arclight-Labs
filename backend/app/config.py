from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Ingestion
    arxiv_query: str = "retrieval augmented generation OR large language models"
    arxiv_max_results: int = 50

    # Embeddings
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Vector store
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection_name: str = "arclight_papers"

    # Generation
    llm_provider: Literal["ollama", "openai"] = "ollama"
    llm_timeout_seconds: float = 120.0
    ollama_model: str = "llama3.1"
    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # API
    cors_origins: str = "http://localhost:3000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
