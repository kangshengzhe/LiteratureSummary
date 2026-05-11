"""
应用配置管理模块
使用 pydantic-settings 进行配置验证和管理
支持从环境变量和 .env 文件加载配置
"""
import os
from pathlib import Path
from typing import Optional, List
from pydantic import Field
from pydantic_settings import BaseSettings
from pydantic import ConfigDict


class Settings(BaseSettings):
    """应用配置类"""
    
    # 阿里云 DashScope API 配置
    dashscope_api_key: str = Field(..., description="阿里云 DashScope API Key")
    
    # LLM 模型配置
    chat_model_name: str = Field(default="qwen-max", description="对话大模型名称")
    embedding_model_name: str = Field(default="text-embedding-v3", description="嵌入模型名称")
    rerank_model_name: str = Field(default="qwen3-rerank", description="重排序模型名称")
    
    # 向量数据库配置
    chroma_persist_dir: str = Field(default="./chroma_db", description="Chroma 持久化目录")
    chroma_collection_name: str = Field(default="rag", description="Chroma 集合名称")
    
    # 文献存储配置
    literature_dir: str = Field(default="./literature_texts", description="文献文本存储目录")
    md5_path: str = Field(default="./md5.txt", description="MD5 去重文件路径")
    
    # RAG 参数配置
    chunk_size: int = Field(default=1500, description="文本分块大小")
    chunk_overlap: int = Field(default=200, description="文本分块重叠大小")
    top_k: int = Field(default=10, description="最终返回文档数")
    retrieval_k: int = Field(default=30, description="初始检索数量")
    rerank_top_k: int = Field(default=10, description="重排序后保留数量")
    max_context_chars: int = Field(default=120000, description="最大上下文字符数")
    similarity_threshold: float = Field(default=0.5, description="相似度阈值")
    
    # 向量模型维度配置
    vector_db_dimension: int = Field(default=1024, description="向量维度")
    
    # 数据库配置
    database_url: str = Field(default="sqlite:///./data/chat_history.db", description="数据库连接URL")
    
    # 应用配置
    app_debug: bool = Field(default=False, description="调试模式")
    app_log_level: str = Field(default="INFO", description="日志级别")
    
    # 文本分割符配置
    separators: List[str] = Field(
        default=["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""],
        description="文本分割符列表"
    )
    
    model_config = ConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
        
    def get_session_config(self, session_id: str = "user_001") -> dict:
        """获取会话配置"""
        return {
            "configurable": {
                "session_id": session_id
            }
        }


# 全局配置实例
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """获取全局配置实例（单例模式）"""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reload_settings() -> Settings:
    """重新加载配置"""
    global _settings
    _settings = Settings()
    return _settings
