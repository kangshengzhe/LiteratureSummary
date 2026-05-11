"""
配置模块测试
"""
import os
import pytest
from unittest.mock import patch


def test_settings_load_from_env():
    """测试从环境变量加载配置"""
    with patch.dict(os.environ, {
        'DASHSCOPE_API_KEY': 'test_api_key',
        'CHAT_MODEL_NAME': 'test-model',
        'CHUNK_SIZE': '500'
    }):
        from src.config.settings import Settings
        settings = Settings()
        
        assert settings.dashscope_api_key == 'test_api_key'
        assert settings.chat_model_name == 'test-model'
        assert settings.chunk_size == 500


def test_settings_default_values():
    """测试默认配置值"""
    # 清除可能影响测试的环境变量
    env_vars_to_remove = ['CHAT_MODEL_NAME', 'EMBEDDING_MODEL_NAME', 'CHUNK_SIZE']
    original_values = {}
    
    for var in env_vars_to_remove:
        if var in os.environ:
            original_values[var] = os.environ.pop(var)
    
    try:
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'test_key'}):
            from src.config.settings import Settings
            settings = Settings()
            
            assert settings.chat_model_name == 'qwen-max'
            assert settings.embedding_model_name == 'text-embedding-v3'
            assert settings.chunk_size == 1500
    finally:
        # 恢复原始环境变量
        for var, value in original_values.items():
            os.environ[var] = value


def test_get_session_config():
    """测试获取会话配置"""
    with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'test_key'}):
        from src.config.settings import Settings
        settings = Settings()
        
        config = settings.get_session_config('test_session')
        assert config['configurable']['session_id'] == 'test_session'
