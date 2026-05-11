"""
对话历史 UI 组件
提供对话历史的展示和管理界面
"""
import streamlit as st
from datetime import datetime
from src.services.chat_history import ChatHistoryService, DocumentManagementService


def init_chat_history_service():
    """初始化对话历史服务"""
    if "chat_history_service" not in st.session_state:
        st.session_state["chat_history_service"] = ChatHistoryService()
    return st.session_state["chat_history_service"]


def init_document_service():
    """初始化文献管理服务"""
    if "document_service" not in st.session_state:
        st.session_state["document_service"] = DocumentManagementService()
    return st.session_state["document_service"]


def render_chat_history_sidebar():
    """渲染对话历史侧边栏"""
    st.sidebar.markdown("---")
    st.sidebar.subheader("💬 对话历史")
    
    history_service = init_chat_history_service()
    
    # 获取所有会话
    sessions = history_service.get_all_sessions()
    
    if not sessions:
        st.sidebar.info("暂无对话历史")
        return
    
    # 显示会话列表
    for session in sessions[:10]:  # 只显示最近10个
        col1, col2 = st.sidebar.columns([4, 1])
        
        with col1:
            # 会话标题和时间
            updated_at = datetime.fromisoformat(session["updated_at"])
            time_str = updated_at.strftime("%m-%d %H:%M")
            
            if st.button(
                f"📝 {session['title'][:20]}... ({time_str})",
                key=f"session_{session['session_id']}",
                use_container_width=True
            ):
                st.session_state["current_session_id"] = session["session_id"]
                st.rerun()
        
        with col2:
            if st.button("🗑️", key=f"delete_{session['session_id']}"):
                history_service.delete_session(session["session_id"])
                st.rerun()
    
    # 新建对话按钮
    if st.sidebar.button("➕ 新建对话", use_container_width=True):
        new_session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        st.session_state["current_session_id"] = new_session_id
        st.session_state["message"] = []
        st.rerun()


def render_chat_history_panel():
    """渲染对话历史详情面板"""
    history_service = init_chat_history_service()
    
    st.subheader("💬 对话历史管理")
    
    # 搜索功能
    search_keyword = st.text_input("🔍 搜索对话内容", placeholder="输入关键词搜索...")
    
    if search_keyword:
        results = history_service.search_messages(search_keyword)
        if results:
            st.write(f"找到 {len(results)} 条相关消息：")
            for msg in results:
                with st.expander(f"{msg['role']} - {msg['created_at'][:16]}"):
                    st.write(msg["content"][:500] + "..." if len(msg["content"]) > 500 else msg["content"])
        else:
            st.info("未找到相关消息")
    
    # 会话列表
    st.markdown("### 📋 历史会话")
    sessions = history_service.get_all_sessions()
    
    if not sessions:
        st.info("暂无对话历史")
        return
    
    for session in sessions:
        with st.expander(f"{session['title']} ({session['message_count']}条消息)"):
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                st.write(f"**会话ID**: {session['session_id']}")
                st.write(f"**创建时间**: {session['created_at'][:16]}")
                st.write(f"**最后更新**: {session['updated_at'][:16]}")
            
            with col2:
                if st.button("查看消息", key=f"view_{session['session_id']}"):
                    st.session_state["view_session_id"] = session["session_id"]
                    st.rerun()
            
            with col3:
                if st.button("删除会话", key=f"del_{session['session_id']}"):
                    history_service.delete_session(session["session_id"])
                    st.rerun()


def render_document_management():
    """渲染文献管理界面"""
    doc_service = init_document_service()
    
    st.subheader("📚 文献管理")
    
    # 标签页
    tab1, tab2, tab3 = st.tabs(["文献列表", "分类管理", "搜索文献"])
    
    with tab1:
        render_document_list(doc_service)
    
    with tab2:
        render_category_management(doc_service)
    
    with tab3:
        render_document_search(doc_service)


def render_document_list(doc_service: DocumentManagementService):
    """渲染文献列表"""
    # 获取分类筛选
    categories = doc_service.get_categories()
    selected_category = st.selectbox("按分类筛选", ["全部"] + categories)
    
    category = None if selected_category == "全部" else selected_category
    
    # 获取文献列表
    documents = doc_service.get_all_documents(category=category)
    
    if not documents:
        st.info("暂无文献")
        return
    
    st.write(f"共 {len(documents)} 篇文献")
    
    for doc in documents:
        with st.expander(f"📄 {doc['filename']}"):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write(f"**上传时间**: {doc['upload_time'][:16]}")
                if doc['file_size']:
                    size_mb = doc['file_size'] / (1024 * 1024)
                    st.write(f"**文件大小**: {size_mb:.2f} MB")
                if doc['page_count']:
                    st.write(f"**页数**: {doc['page_count']}")
                if doc['chunk_count']:
                    st.write(f"**分块数**: {doc['chunk_count']}")
                
                # 标签
                if doc['tags']:
                    tags_str = " ".join([f"`{tag}`" for tag in doc['tags']])
                    st.write(f"**标签**: {tags_str}")
                
                # 摘要
                if doc['summary']:
                    st.write(f"**摘要**: {doc['summary'][:200]}...")
            
            with col2:
                # 分类编辑
                new_category = st.text_input(
                    "分类",
                    value=doc['category'] or "",
                    key=f"cat_{doc['file_hash']}"
                )
                
                if st.button("更新分类", key=f"update_{doc['file_hash']}"):
                    doc_service.update_document(doc['file_hash'], category=new_category)
                    st.success("更新成功")
                    st.rerun()
                
                # 删除按钮
                if st.button("删除文献", key=f"delete_doc_{doc['file_hash']}"):
                    doc_service.delete_document(doc['file_hash'])
                    st.success("删除成功")
                    st.rerun()


def render_category_management(doc_service: DocumentManagementService):
    """渲染分类管理"""
    categories = doc_service.get_categories()
    
    st.write("**现有分类**:")
    if categories:
        for cat in categories:
            st.write(f"- {cat}")
    else:
        st.info("暂无分类")
    
    st.markdown("---")
    st.write("**批量设置分类**")
    
    documents = doc_service.get_all_documents()
    if documents:
        selected_docs = st.multiselect(
            "选择文献",
            [doc['filename'] for doc in documents],
            key="batch_category_docs"
        )
        
        new_category = st.text_input("新分类名称", key="new_category_name")
        
        if st.button("批量更新") and selected_docs and new_category:
            for doc in documents:
                if doc['filename'] in selected_docs:
                    doc_service.update_document(doc['file_hash'], category=new_category)
            st.success(f"已更新 {len(selected_docs)} 篇文献的分类")
            st.rerun()


def render_document_search(doc_service: DocumentManagementService):
    """渲染文献搜索"""
    search_keyword = st.text_input("搜索文献", placeholder="输入文件名或摘要关键词...")
    
    if search_keyword:
        results = doc_service.search_documents(search_keyword)
        
        if results:
            st.write(f"找到 {len(results)} 篇相关文献：")
            for doc in results:
                st.write(f"- **{doc['filename']}** ({doc['upload_time'][:16]})")
        else:
            st.info("未找到相关文献")
