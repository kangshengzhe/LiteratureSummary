"""
对话历史服务测试
"""
import pytest
from unittest.mock import patch, MagicMock
from datetime import datetime, timezone


class TestChatHistoryService:
    """对话历史服务测试类"""
    
    @patch('src.services.chat_history.get_db_manager')
    def test_create_session(self, mock_db_manager):
        """测试创建会话"""
        with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'test_key'}):
            # Mock数据库会话
            mock_session = MagicMock()
            mock_db = MagicMock()
            mock_db.query.return_value.filter.return_value.first.return_value = None
            mock_db_manager.return_value.get_session.return_value = mock_db
            
            from src.services.chat_history import ChatHistoryService
            service = ChatHistoryService()
            
            # 测试创建会话
            session = service.create_session('test_001', '测试会话')
            
            assert mock_db.add.called
            assert mock_db.commit.called
    
    @patch('src.services.chat_history.get_db_manager')
    def test_save_message(self, mock_db_manager):
        """测试保存消息"""
        with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'test_key'}):
            mock_db = MagicMock()
            mock_db.query.return_value.filter.return_value.first.return_value = MagicMock()
            mock_db_manager.return_value.get_session.return_value = mock_db
            
            from src.services.chat_history import ChatHistoryService
            service = ChatHistoryService()
            
            # 测试保存消息
            service.save_message('test_001', 'user', '测试消息')
            
            assert mock_db.add.called
            assert mock_db.commit.called
    
    @patch('src.services.chat_history.get_db_manager')
    def test_get_messages(self, mock_db_manager):
        """测试获取消息"""
        with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'test_key'}):
            mock_message = MagicMock()
            mock_message.id = 1
            mock_message.role = 'user'
            mock_message.content = '测试消息'
            mock_message.created_at = datetime.now(timezone.utc)
            
            mock_db = MagicMock()
            mock_db.query.return_value.filter.return_value.order_by.return_value.limit.return_value.all.return_value = [mock_message]
            mock_db_manager.return_value.get_session.return_value = mock_db
            
            from src.services.chat_history import ChatHistoryService
            service = ChatHistoryService()
            
            # 测试获取消息
            messages = service.get_messages('test_001')
            
            assert len(messages) == 1
            assert messages[0]['role'] == 'user'
            assert messages[0]['content'] == '测试消息'


class TestDocumentManagementService:
    """文献管理服务测试类"""
    
    @patch('src.services.chat_history.get_db_manager')
    def test_save_document_metadata(self, mock_db_manager):
        """测试保存文献元数据"""
        with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'test_key'}):
            mock_db = MagicMock()
            mock_db.query.return_value.filter.return_value.first.return_value = None
            mock_db_manager.return_value.get_session.return_value = mock_db
            
            from src.services.chat_history import DocumentManagementService
            service = DocumentManagementService()
            
            # 测试保存文献元数据
            doc = service.save_document_metadata(
                filename='test.pdf',
                file_hash='abc123',
                file_size=1024,
                page_count=10
            )
            
            assert mock_db.add.called
            assert mock_db.commit.called
    
    @patch('src.services.chat_history.get_db_manager')
    def test_get_all_documents(self, mock_db_manager):
        """测试获取所有文献"""
        with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'test_key'}):
            mock_doc = MagicMock()
            mock_doc.id = 1
            mock_doc.filename = 'test.pdf'
            mock_doc.file_hash = 'abc123'
            mock_doc.upload_time = datetime.now(timezone.utc)
            mock_doc.file_size = 1024
            mock_doc.page_count = 10
            mock_doc.chunk_count = 50
            mock_doc.category = '机器学习'
            mock_doc.tags = '["深度学习", "RAG"]'
            mock_doc.summary = '测试摘要'
            
            mock_db = MagicMock()
            mock_db.query.return_value.filter.return_value.order_by.return_value.limit.return_value.all.return_value = [mock_doc]
            mock_db_manager.return_value.get_session.return_value = mock_db
            
            from src.services.chat_history import DocumentManagementService
            service = DocumentManagementService()
            
            # 测试获取所有文献
            docs = service.get_all_documents()
            
            assert len(docs) == 1
            assert docs[0]['filename'] == 'test.pdf'
            assert docs[0]['category'] == '机器学习'
