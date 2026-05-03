from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "medai"
    port: int = 8001
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
