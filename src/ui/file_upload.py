"""
文献上传模块
功能：处理文献上传、解析和管理
"""
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile


def handle_file_upload(kb_service):
    """处理文件上传"""
    st.header("📁 文献上传区")
    uploaded_files: list[UploadedFile] | None = st.file_uploader(
        "上传PDF文献（支持多文件）",
        type=["pdf"],
        accept_multiple_files=True
    )

    if "_uploaded_files" not in st.session_state:
        st.session_state["_uploaded_files"] = set()

    new_files = []
    if uploaded_files:
        for file in uploaded_files:
            file_id = f"{file.name}_{file.size}"
            if file_id not in st.session_state["_uploaded_files"]:
                new_files.append((file, file_id))

    if not new_files:
        return

    for file, file_id in new_files:
        file_name = file.name
        file_bytes = file.getvalue()

        msg = st.info(f"正在处理 {file_name}...")

        try:
            result = kb_service.upload_by_str(file_bytes, file_name, on_progress=None)
            if "成功" in result:
                msg.success(f"[OK] {file_name} 处理完成")
            elif "跳过" in result:
                msg.warning(f"[SKIP] {file_name} 已跳过")
            else:
                msg.error(f"[ERR] {file_name} 处理失败: {result}")
        except Exception as e:
            msg.error(f"[ERR] 解析失败: {str(e)}")

        st.session_state["_uploaded_files"].add(file_id)


def display_knowledge_base_stats(kb_service):
    """显示知识库统计信息"""
    st.sidebar.divider()
    st.sidebar.subheader("📊 知识库总览")
    try:
        doc_count, doc_names = kb_service.get_knowledge_base_stats()
        st.sidebar.success(f"已上传文献：{doc_count} 篇")
        if doc_count > 0:
            st.sidebar.write("**文献列表**：")
            for name in doc_names:
                col1, col2 = st.sidebar.columns([4, 1])
                with col1:
                    st.caption(f"- {name}")
                with col2:
                    if st.button("🗑️", key=f"del_sidebar_{name}", help=f"删除 {name}"):
                        # 删除向量数据
                        kb_service.delete_document(name)
                        # 删除文件历史记录（如果有的话）
                        try:
                            from src.services.chat_history import DocumentManagementService
                            doc_service = DocumentManagementService()
                            from src.utils.knowledge_base import get_bytes_md5
                            # 这里需要根据文件名找到对应的hash，简化处理
                            pass
                        except Exception:
                            pass
                        st.rerun()
    except Exception:
        st.sidebar.info("暂无文献，请上传PDF~")
