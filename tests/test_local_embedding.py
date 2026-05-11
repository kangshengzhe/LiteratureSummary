"""
本地嵌入测试
"""
import pytest


def test_simple_embedding_service_import():
    """测试嵌入服务导入"""
    from src.models.simple_embedding import SimpleEmbeddingService
    assert SimpleEmbeddingService is not None


def test_simple_embedding_service_creation():
    """测试嵌入服务创建"""
    from src.models.simple_embedding import SimpleEmbeddingService
    embedding_service = SimpleEmbeddingService()
    assert embedding_service is not None


@pytest.mark.skip(reason="需要真实API Key才能测试")
def test_embedding_query():
    """测试嵌入查询"""
    from src.models.simple_embedding import SimpleEmbeddingService
    embedding_service = SimpleEmbeddingService()
    
    test_text = "这是一个测试文本"
    embedding = embedding_service.embed_query(test_text)
    
    assert isinstance(embedding, list)
    assert len(embedding) > 0
