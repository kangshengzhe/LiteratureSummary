"""
最终配置测试
"""
import pytest


def test_final_configuration():
    """测试最终配置"""
    from src.config.settings import get_settings
    settings = get_settings()
    
    assert settings.dashscope_api_key is not None
    assert len(settings.dashscope_api_key) > 0
    assert settings.chat_model_name is not None
    assert settings.embedding_model_name is not None
    assert settings.chunk_size > 0
    assert settings.top_k > 0
