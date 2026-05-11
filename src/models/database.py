"""
数据库模型定义
使用 SQLAlchemy ORM 定义对话历史相关的数据表
"""
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, ForeignKey, Boolean
from sqlalchemy.orm import DeclarativeBase, sessionmaker, relationship
from src.config.settings import get_settings


class Base(DeclarativeBase):
    pass


def _utcnow():
    """获取UTC当前时间"""
    return datetime.now(timezone.utc)


class ChatSession(Base):
    """对话会话表"""
    __tablename__ = "chat_sessions"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(100), unique=True, nullable=False, index=True)
    title = Column(String(200), nullable=True)
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)
    is_active = Column(Boolean, default=True, nullable=False)
    
    # 关联消息
    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<ChatSession(id={self.id}, session_id='{self.session_id}')>"


class ChatMessage(Base):
    """对话消息表"""
    __tablename__ = "chat_messages"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(100), ForeignKey("chat_sessions.session_id"), nullable=False)
    role = Column(String(20), nullable=False)  # 'user' or 'assistant'
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=_utcnow)
    
    # 关联会话
    session = relationship("ChatSession", back_populates="messages")
    
    def __repr__(self):
        return f"<ChatMessage(id={self.id}, role='{self.role}')>"


class DocumentMetadata(Base):
    """文献元数据表"""
    __tablename__ = "document_metadata"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(500), nullable=False, index=True)
    file_hash = Column(String(64), nullable=False, index=True)  # MD5
    upload_time = Column(DateTime, default=_utcnow)
    file_size = Column(Integer, nullable=True)
    page_count = Column(Integer, nullable=True)
    chunk_count = Column(Integer, nullable=True)
    category = Column(String(100), nullable=True)
    tags = Column(String(500), nullable=True)  # JSON 格式存储
    summary = Column(Text, nullable=True)
    is_deleted = Column(Boolean, default=False, nullable=False)
    
    def __repr__(self):
        return f"<DocumentMetadata(filename='{self.filename}')>"


class DatabaseManager:
    """数据库管理器"""
    
    def __init__(self, database_url: str = None):
        settings = get_settings()
        self.database_url = database_url or settings.database_url
        self.engine = create_engine(self.database_url, echo=settings.app_debug)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        
    def create_tables(self):
        """创建所有表"""
        Base.metadata.create_all(bind=self.engine)
        
    def get_session(self):
        """获取数据库会话"""
        db = self.SessionLocal()
        try:
            return db
        except Exception:
            db.close()
            raise
            
    def drop_tables(self):
        """删除所有表（危险操作）"""
        Base.metadata.drop_all(bind=self.engine)


# 全局数据库管理器实例
_db_manager: Optional[DatabaseManager] = None


def get_db_manager() -> DatabaseManager:
    """获取全局数据库管理器实例"""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
        _db_manager.create_tables()
    return _db_manager


def get_db():
    """获取数据库会话（用于依赖注入）"""
    db_manager = get_db_manager()
    db = db_manager.get_session()
    try:
        yield db
    finally:
        db.close()
