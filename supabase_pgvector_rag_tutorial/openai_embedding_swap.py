"""Small reference showing how to swap the local model for OpenAI.

Use schema_openai_1536.sql before using this embedding model.
This requires OPENAI_API_KEY and paid API access.
"""

from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
