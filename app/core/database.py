from motor.motor_asyncio import AsyncIOMotorClient
from .config import settings
from typing import AsyncGenerator


client: AsyncIOMotorClient = None
database = None


async def connect_to_mongo():
    """Connect to MongoDB"""
    global client, database
    client = AsyncIOMotorClient(settings.mongodb_uri)
    database = client[settings.mongodb_db_name]
    print(f"Connected to MongoDB: {settings.mongodb_uri}/{settings.mongodb_db_name}")


async def close_mongo_connection():
    """Close MongoDB connection"""
    global client
    if client:
        client.close()
        print("MongoDB connection closed")


async def get_db():
    """Get database instance"""
    if database is None:
        await connect_to_mongo()
    return database
