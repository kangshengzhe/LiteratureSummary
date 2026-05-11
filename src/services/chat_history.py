"""
对话历史服务
提供对话历史的持久化存储和查询功能
"""
import json
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import desc
from src.models.database import get_db_manager, ChatSession, ChatMessage, DocumentMetadata


class ChatHistoryService:
    """对话历史服务"""
    
    def __init__(self):
        self.db_manager = get_db_manager()
        
    def _get_db(self) -> Session:
        """获取数据库会话"""
        return self.db_manager.get_session()
    
    # ==================== 会话管理 ====================
    
    def create_session(self, session_id: str, title: str = None) -> ChatSession:
        """创建新会话"""
        db = self._get_db()
        try:
            # 检查会话是否已存在
            existing = db.query(ChatSession).filter(
                ChatSession.session_id == session_id
            ).first()
            
            if existing:
                return existing
            
            # 创建新会话
            session = ChatSession(
                session_id=session_id,
                title=title or f"对话 {datetime.now().strftime('%Y-%m-%d %H:%M')}"
            )
            db.add(session)
            db.commit()
            db.refresh(session)
            return session
        finally:
            db.close()
    
    def get_session(self, session_id: str) -> Optional[ChatSession]:
        """获取会话信息"""
        db = self._get_db()
        try:
            return db.query(ChatSession).filter(
                ChatSession.session_id == session_id
            ).first()
        finally:
            db.close()
    
    def get_all_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """获取所有会话列表"""
        db = self._get_db()
        try:
            sessions = db.query(ChatSession).filter(
                ChatSession.is_active == True
            ).order_by(desc(ChatSession.updated_at)).limit(limit).all()
            
            result = []
            for session in sessions:
                # 获取最后一条消息作为预览
                last_message = db.query(ChatMessage).filter(
                    ChatMessage.session_id == session.session_id
                ).order_by(desc(ChatMessage.created_at)).first()
                
                result.append({
                    "session_id": session.session_id,
                    "title": session.title,
                    "created_at": session.created_at.isoformat(),
                    "updated_at": session.updated_at.isoformat(),
                    "message_count": len(session.messages),
                    "last_message": last_message.content[:100] if last_message else None
                })
            
            return result
        finally:
            db.close()
    
    def update_session_title(self, session_id: str, title: str) -> bool:
        """更新会话标题"""
        db = self._get_db()
        try:
            session = db.query(ChatSession).filter(
                ChatSession.session_id == session_id
            ).first()
            
            if session:
                session.title = title
                session.updated_at = datetime.now(timezone.utc)
                db.commit()
                return True
            return False
        finally:
            db.close()
    
    def delete_session(self, session_id: str) -> bool:
        """删除会话（软删除）"""
        db = self._get_db()
        try:
            session = db.query(ChatSession).filter(
                ChatSession.session_id == session_id
            ).first()
            
            if session:
                session.is_active = False
                session.updated_at = datetime.now(timezone.utc)
                db.commit()
                return True
            return False
        finally:
            db.close()
    
    # ==================== 消息管理 ====================
    
    def save_message(self, session_id: str, role: str, content: str) -> ChatMessage:
        """保存消息"""
        db = self._get_db()
        try:
            # 确保会话存在
            self.create_session(session_id)
            
            # 创建消息
            message = ChatMessage(
                session_id=session_id,
                role=role,
                content=content
            )
            db.add(message)
            
            # 更新会话时间
            session = db.query(ChatSession).filter(
                ChatSession.session_id == session_id
            ).first()
            if session:
                session.updated_at = datetime.now(timezone.utc)
            
            db.commit()
            db.refresh(message)
            return message
        finally:
            db.close()
    
    def get_messages(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        """获取会话消息"""
        db = self._get_db()
        try:
            messages = db.query(ChatMessage).filter(
                ChatMessage.session_id == session_id
            ).order_by(ChatMessage.created_at).limit(limit).all()
            
            return [
                {
                    "id": msg.id,
                    "role": msg.role,
                    "content": msg.content,
                    "created_at": msg.created_at.isoformat()
                }
                for msg in messages
            ]
        finally:
            db.close()
    
    def search_messages(self, keyword: str, session_id: str = None, limit: int = 50) -> List[Dict[str, Any]]:
        """搜索消息内容"""
        db = self._get_db()
        try:
            query = db.query(ChatMessage).filter(
                ChatMessage.content.contains(keyword)
            )
            
            if session_id:
                query = query.filter(ChatMessage.session_id == session_id)
            
            messages = query.order_by(desc(ChatMessage.created_at)).limit(limit).all()
            
            return [
                {
                    "id": msg.id,
                    "session_id": msg.session_id,
                    "role": msg.role,
                    "content": msg.content,
                    "created_at": msg.created_at.isoformat()
                }
                for msg in messages
            ]
        finally:
            db.close()
    
    def get_message_count(self, session_id: str) -> int:
        """获取会话消息数量"""
        db = self._get_db()
        try:
            return db.query(ChatMessage).filter(
                ChatMessage.session_id == session_id
            ).count()
        finally:
            db.close()
    
    def clear_session_messages(self, session_id: str) -> bool:
        """清空会话消息"""
        db = self._get_db()
        try:
            db.query(ChatMessage).filter(
                ChatMessage.session_id == session_id
            ).delete()
            db.commit()
            return True
        except Exception:
            db.rollback()
            return False
        finally:
            db.close()


class DocumentManagementService:
    """文献管理服务"""
    
    def __init__(self):
        self.db_manager = get_db_manager()
        
    def _get_db(self) -> Session:
        """获取数据库会话"""
        return self.db_manager.get_session()
    
    def save_document_metadata(self, filename: str, file_hash: str, 
                              file_size: int = None, page_count: int = None,
                              chunk_count: int = None, category: str = None,
                              tags: List[str] = None, summary: str = None) -> DocumentMetadata:
        """保存文献元数据"""
        db = self._get_db()
        try:
            # 检查是否已存在
            existing = db.query(DocumentMetadata).filter(
                DocumentMetadata.file_hash == file_hash,
                DocumentMetadata.is_deleted == False
            ).first()
            
            if existing:
                # 更新现有记录
                existing.filename = filename
                existing.file_size = file_size or existing.file_size
                existing.page_count = page_count or existing.page_count
                existing.chunk_count = chunk_count or existing.chunk_count
                existing.category = category or existing.category
                existing.tags = json.dumps(tags) if tags else existing.tags
                existing.summary = summary or existing.summary
                db.commit()
                db.refresh(existing)
                return existing
            
            # 创建新记录
            doc = DocumentMetadata(
                filename=filename,
                file_hash=file_hash,
                file_size=file_size,
                page_count=page_count,
                chunk_count=chunk_count,
                category=category,
                tags=json.dumps(tags) if tags else None,
                summary=summary
            )
            db.add(doc)
            db.commit()
            db.refresh(doc)
            return doc
        finally:
            db.close()
    
    def get_all_documents(self, category: str = None, limit: int = 100) -> List[Dict[str, Any]]:
        """获取所有文献"""
        db = self._get_db()
        try:
            query = db.query(DocumentMetadata).filter(
                DocumentMetadata.is_deleted == False
            )
            
            if category:
                query = query.filter(DocumentMetadata.category == category)
            
            docs = query.order_by(desc(DocumentMetadata.upload_time)).limit(limit).all()
            
            return [
                {
                    "id": doc.id,
                    "filename": doc.filename,
                    "file_hash": doc.file_hash,
                    "upload_time": doc.upload_time.isoformat(),
                    "file_size": doc.file_size,
                    "page_count": doc.page_count,
                    "chunk_count": doc.chunk_count,
                    "category": doc.category,
                    "tags": json.loads(doc.tags) if doc.tags else [],
                    "summary": doc.summary
                }
                for doc in docs
            ]
        finally:
            db.close()
    
    def get_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """根据哈希获取文献"""
        db = self._get_db()
        try:
            doc = db.query(DocumentMetadata).filter(
                DocumentMetadata.file_hash == file_hash,
                DocumentMetadata.is_deleted == False
            ).first()
            
            if doc:
                return {
                    "id": doc.id,
                    "filename": doc.filename,
                    "file_hash": doc.file_hash,
                    "upload_time": doc.upload_time.isoformat(),
                    "file_size": doc.file_size,
                    "page_count": doc.page_count,
                    "chunk_count": doc.chunk_count,
                    "category": doc.category,
                    "tags": json.loads(doc.tags) if doc.tags else [],
                    "summary": doc.summary
                }
            return None
        finally:
            db.close()
    
    def update_document(self, file_hash: str, **kwargs) -> bool:
        """更新文献信息"""
        db = self._get_db()
        try:
            doc = db.query(DocumentMetadata).filter(
                DocumentMetadata.file_hash == file_hash,
                DocumentMetadata.is_deleted == False
            ).first()
            
            if not doc:
                return False
            
            # 更新允许的字段
            allowed_fields = ['category', 'tags', 'summary']
            for key, value in kwargs.items():
                if key in allowed_fields:
                    if key == 'tags' and isinstance(value, list):
                        value = json.dumps(value)
                    setattr(doc, key, value)
            
            db.commit()
            return True
        finally:
            db.close()
    
    def delete_document(self, file_hash: str) -> bool:
        """删除文献（软删除）"""
        db = self._get_db()
        try:
            doc = db.query(DocumentMetadata).filter(
                DocumentMetadata.file_hash == file_hash
            ).first()
            
            if doc:
                doc.is_deleted = True
                db.commit()
                return True
            return False
        finally:
            db.close()
    
    def get_categories(self) -> List[str]:
        """获取所有分类"""
        db = self._get_db()
        try:
            categories = db.query(DocumentMetadata.category).filter(
                DocumentMetadata.is_deleted == False,
                DocumentMetadata.category.isnot(None)
            ).distinct().all()
            
            return [cat[0] for cat in categories if cat[0]]
        finally:
            db.close()
    
    def search_documents(self, keyword: str) -> List[Dict[str, Any]]:
        """搜索文献"""
        db = self._get_db()
        try:
            docs = db.query(DocumentMetadata).filter(
                DocumentMetadata.is_deleted == False,
                (DocumentMetadata.filename.contains(keyword)) |
                (DocumentMetadata.summary.contains(keyword))
            ).order_by(desc(DocumentMetadata.upload_time)).all()
            
            return [
                {
                    "id": doc.id,
                    "filename": doc.filename,
                    "file_hash": doc.file_hash,
                    "upload_time": doc.upload_time.isoformat(),
                    "file_size": doc.file_size,
                    "page_count": doc.page_count,
                    "chunk_count": doc.chunk_count,
                    "category": doc.category,
                    "tags": json.loads(doc.tags) if doc.tags else [],
                    "summary": doc.summary
                }
                for doc in docs
            ]
        finally:
            db.close()
