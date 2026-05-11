"""
云端API测试
"""
import pytest


def test_rerank_service_import():
    """测试重排序服务导入"""
    from src.services.rerank_service import RerankService
    assert RerankService is not None


def test_literature_summarizer_import():
    """测试文献摘要器导入"""
    from src.services.literature_summarizer import LiteratureSummarizer
    assert LiteratureSummarizer is not None
