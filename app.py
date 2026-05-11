"""
主应用程序入口
功能：整合所有模块，启动应用
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

def _check_and_clean_db():
    """检查并清理数据库（如果维度不匹配）"""
    import shutil
    from src.config.settings import get_settings
    settings = get_settings()
    
    db_file = os.path.join(settings.chroma_persist_dir, "chroma.sqlite3")
    expected_dim = settings.vector_db_dimension
    
    if not os.path.exists(db_file):
        return
    
    try:
        import sqlite3
        conn = sqlite3.connect(db_file)
        cursor = conn.cursor()
        cursor.execute("SELECT dimension FROM collections WHERE name = ?", 
                      (settings.chroma_collection_name,))
        row = cursor.fetchone()
        conn.close()
        
        if row and row[0] is not None and row[0] != expected_dim:
            print(f"[启动检查] 检测到数据库维度 {row[0]}，与当前模型维度 {expected_dim} 不匹配，正在删除重建...")
            shutil.rmtree(settings.chroma_persist_dir, ignore_errors=True)
            os.makedirs(settings.chroma_persist_dir, exist_ok=True)
            print("[启动检查] 数据库已重建")
    except Exception as e:
        print(f"[启动检查] 数据库检查出错: {e}")
        shutil.rmtree(settings.chroma_persist_dir, ignore_errors=True)
        os.makedirs(settings.chroma_persist_dir, exist_ok=True)


# 启动时检查数据库
_check_and_clean_db()

# 创建数据目录
os.makedirs("./data", exist_ok=True)

import streamlit as st
from src.config.settings import get_settings
from src.ui.page_setup import setup_page_config, setup_session_state
from src.ui.file_upload import handle_file_upload, display_knowledge_base_stats
from src.utils.performance_monitor import setup_performance_panel
from src.ui.chat_interface import handle_user_input, setup_chat_interface, get_chat_input
from src.ui.history_panel import (
    render_chat_history_sidebar, 
    render_chat_history_panel,
    render_document_management
)
from src.ui.eval_panel import render_eval_panel


def main():
    """主函数"""
    settings = get_settings()
    
    setup_page_config()
    setup_session_state()

    # 侧边栏
    with st.sidebar:
        # 文件上传
        handle_file_upload(st.session_state["kb_service"])
        display_knowledge_base_stats(st.session_state["kb_service"])
        
        # 性能监控
        if "rag" in st.session_state:
            setup_performance_panel(st.session_state["rag"])
        
        # 对话历史
        render_chat_history_sidebar()

    # 主界面标签页
    tab1, tab2, tab3, tab4 = st.tabs(["💬 智能问答", "📚 文献管理", "📋 对话历史", "📊 系统评估"])
    
    with tab1:
        # 聊天界面
        setup_chat_interface()
        user_input = get_chat_input()

        if user_input:
            handle_user_input(
                user_input,
                st.session_state["kb_service"],
                st.session_state["rag"],
                settings.get_session_config()
            )
    
    with tab2:
        # 文献管理
        render_document_management()
    
    with tab3:
        # 对话历史
        render_chat_history_panel()
    
    with tab4:
        # 系统评估
        render_eval_panel(st.session_state.get("rag"))


if __name__ == "__main__":
    main()
