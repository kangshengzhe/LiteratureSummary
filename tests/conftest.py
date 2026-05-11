"""
Pytest 配置文件
提供测试夹具和配置
"""
import os
import pytest
from unittest.mock import patch


@pytest.fixture(autouse=True)
def setup_test_env():
    """设置测试环境变量"""
    with patch.dict(os.environ, {
        'DASHSCOPE_API_KEY': 'test_api_key_for_testing',
        'CHAT_MODEL_NAME': 'test-model',
        'EMBEDDING_MODEL_NAME': 'test-embedding',
        'DATABASE_URL': 'sqlite:///./test_data/test.db',
        'APP_DEBUG': 'true'
    }):
        yield


@pytest.fixture
def mock_db_session():
    """模拟数据库会话"""
    from unittest.mock import MagicMock
    return MagicMock()


@pytest.fixture
def sample_pdf_bytes():
    """示例PDF字节数据"""
    # 这里返回一个简单的PDF字节数据用于测试
    # 实际使用时可能需要更复杂的PDF生成
    return b'%PDF-1.4 test content'
