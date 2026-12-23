from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_session_token: str = ""
    aws_region: str = "us-east-1"
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-6-luna"
    openai_embed_model: str = "text-embedding-3-small"
    pinecone_api_key: str = ""
    pinecone_index: str = "enterprise-multi-agent"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    database_url: str = ""
    rius_api_key: str = ""
    rius_service_name: str = "enterprise-multi-agent"
    rius_capture_content: bool = False
    enable_nemo: bool = True
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
