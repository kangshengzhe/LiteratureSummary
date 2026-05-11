"""
数据库模型测试
"""
import pytest
from unittest.mock import patch, MagicMock


def test_chat_session_creation():
    """测试创建对话会话"""
    with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'test_key'}):
        from src.models.database import ChatSession
        
        session = ChatSession(
            session_id='test_001',
            title='测试会话'
        )
        
        assert session.session_id == 'test_001'
        assert session.title == '测试会话'
        # is_active 在实例化时为 None，只有在数据库中才会使用默认值
        # 这是 SQLAlchemy 的正常行为


def test_chat_message_creation():
    """测试创建对话消息"""
    with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'test_key'}):
        from src.models.database import ChatMessage
        
        message = ChatMessage(
            session_id='test_001',
            role='user',
            content='测试消息'
        )
        
        assert message.session_id == 'test_001'
        assert message.role == 'user'
        assert message.content == '测试消息'


def test_document_metadata_creation():
    """测试创建文献元数据"""
    with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'test_key'}):
        from src.models.database import DocumentMetadata
        
        doc = DocumentMetadata(
            filename='test.pdf',
            file_hash='abc123',
            file_size=1024,
            page_count=10
        )
        
        assert doc.filename == 'test.pdf'
        assert doc.file_hash == 'abc123'
        # is_deleted 在实例化时为 None，只有在数据库中才会使用默认值
        # 这是 SQLAlchemy 的正常行为


def test_chat_session_table_name():
    """测试对话会话表名"""
    with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'test_key'}):
        from src.models.database import ChatSession
        
        assert ChatSession.__tablename__ == "chat_sessions"


def test_chat_message_table_name():
    """测试对话消息表名"""
    with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'test_key'}):
        from src.models.database import ChatMessage
        
        assert ChatMessage.__tablename__ == "chat_messages"


def test_document_metadata_table_name():
    """测试文献元数据表名"""
    with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'test_key'}):
        from src.models.database import DocumentMetadata
        
        assert DocumentMetadata.__tablename__ == "document_metadata"
