"""
测试知识库服务（使用本地嵌入）
"""
import pytest


def test_knowledge_base_service_import():
    """测试知识库服务导入"""
    from src.services.knowledge_base import KnowledgeBaseService
    assert KnowledgeBaseService is not None


def test_knowledge_base_service_creation():
    """测试知识库服务创建"""
    from src.services.knowledge_base import KnowledgeBaseService
    kb_service = KnowledgeBaseService()
    assert kb_service is not None


def test_knowledge_base_stats():
    """测试知识库统计功能"""
    from src.services.knowledge_base import KnowledgeBaseService
    kb_service = KnowledgeBaseService()
    
    doc_count, doc_names = kb_service.get_knowledge_base_stats()
    assert isinstance(doc_count, int)
    assert isinstance(doc_names, list)
