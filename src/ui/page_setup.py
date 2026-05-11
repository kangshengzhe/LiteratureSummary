"""
页面配置模块
功能：Streamlit页面基础配置
"""
import streamlit as st
from src.config.settings import get_settings


def setup_page_config():
    """设置页面基础配置"""
    st.set_page_config(
        page_title="LiteratureSummary - 智能文献问答助手",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    st.title("📚 LiteratureSummary - 智能文献问答助手")
    st.divider()


def setup_session_state():
    """初始化会话状态"""
    settings = get_settings()
    
    if "message" not in st.session_state:
        st.session_state["message"] = [
            {"role": "assistant", "content": "你好！请先上传PDF文献，我将基于文献为你解答问题~"}
        ]

    if "kb_service" not in st.session_state or "rag" not in st.session_state:
        from src.services.vector_stores import VectorStoreService
        vector_store = VectorStoreService(use_local_embedding=False)

    if "kb_service" not in st.session_state:
        from src.services.knowledge_base import KnowledgeBaseService
        from src.utils.debug_logger import debug_logger
        debug_logger.log("pre-fix", "H1", "session_setup", "Initializing KnowledgeBaseService", {})
        st.session_state["kb_service"] = KnowledgeBaseService(vector_store=vector_store)

    if "rag" not in st.session_state:
        from src.utils.debug_logger import debug_logger
        debug_logger.log("pre-fix", "H2", "session_setup", "Initializing RagService", {})
        from src.services.rag import RagService
        st.session_state["rag"] = RagService(vs=vector_store)
