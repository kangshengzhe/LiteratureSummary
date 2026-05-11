"""
问答模块
功能：处理用户问答和对话管理
支持对话历史持久化
"""
import streamlit as st
from datetime import datetime
from src.utils.debug_logger import debug_logger
from src.services.chat_history import ChatHistoryService


def get_history_service() -> ChatHistoryService:
    """获取对话历史服务"""
    if "chat_history_service" not in st.session_state:
        st.session_state["chat_history_service"] = ChatHistoryService()
    return st.session_state["chat_history_service"]


def get_or_create_session_id() -> str:
    """获取或创建会话ID"""
    if "current_session_id" not in st.session_state:
        st.session_state["current_session_id"] = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return st.session_state["current_session_id"]


def handle_user_input(user_input, kb_service, rag_service, session_config):
    """处理用户输入"""
    debug_logger.log(
        "pre-fix",
        "H4",
        "user_input",
        "Received user input for QA",
        {"input_preview": user_input[:200], "input_len": len(user_input)},
    )
    
    # 获取会话ID和历史服务
    session_id = get_or_create_session_id()
    history_service = get_history_service()
    
    st.chat_message("user").write(user_input)
    st.session_state["message"].append({"role": "user", "content": user_input})
    
    # 保存用户消息到数据库
    history_service.save_message(session_id, "user", user_input)

    ai_answer = []
    
    # 判断是否上传文献
    try:
        total_count, _ = kb_service.get_knowledge_base_stats()
        if total_count == 0:
            error_msg = "请先在左侧上传PDF文献，再进行提问~"
            st.chat_message("assistant").error(error_msg)
            st.session_state["message"].append({"role": "assistant", "content": error_msg})
            # 保存错误消息
            history_service.save_message(session_id, "assistant", error_msg)
        else:
            with st.spinner("正在检索文献并思考..."):
                try:
                    res_stream = rag_service.answer_stream(user_input)

                    placeholder = st.chat_message("assistant").empty()
                    full_text = ""
                    for chunk in res_stream:
                        full_text += chunk
                        placeholder.markdown(full_text + "▌")
                        ai_answer.append(chunk)
                    placeholder.markdown(full_text)

                    full_answer = "".join(ai_answer)
                    st.session_state["message"].append({"role": "assistant", "content": full_answer})
                    
                    # 保存AI回复到数据库
                    history_service.save_message(session_id, "assistant", full_answer)
                    
                    # 更新会话标题（使用用户的第一条消息）
                    if len(st.session_state["message"]) == 2:  # 第一轮对话
                        title = user_input[:50] + "..." if len(user_input) > 50 else user_input
                        history_service.update_session_title(session_id, title)

                except Exception as e:
                    debug_logger.log(
                        "pre-fix",
                        "H5",
                        "rag_exception",
                        "rag.chain.stream raised exception",
                        {"error": str(e), "error_type": type(e).__name__},
                    )
                    error_msg = f"回答失败：{str(e)}"
                    st.chat_message("assistant").error(error_msg)
                    st.session_state["message"].append({"role": "assistant", "content": error_msg})
                    # 保存错误消息
                    history_service.save_message(session_id, "assistant", error_msg)
    except Exception:
        error_msg = "请先在左侧上传PDF文献，再进行提问~"
        st.chat_message("assistant").error(error_msg)
        st.session_state["message"].append({"role": "assistant", "content": error_msg})
        # 保存错误消息
        history_service.save_message(session_id, "assistant", error_msg)


def display_chat_history(messages):
    """显示聊天历史"""
    for msg in messages:
        st.chat_message(msg["role"]).write(msg["content"])


def load_session_messages(session_id: str):
    """从数据库加载会话消息"""
    history_service = get_history_service()
    messages = history_service.get_messages(session_id)
    
    # 转换为session_state格式
    st.session_state["message"] = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in messages
    ]


def setup_chat_interface():
    """设置聊天界面"""
    st.header("💬 智能问答区")
    
    # 检查是否需要加载历史会话
    if "view_session_id" in st.session_state:
        session_id = st.session_state.pop("view_session_id")
        st.session_state["current_session_id"] = session_id
        load_session_messages(session_id)
    
    # 展示历史对话
    display_chat_history(st.session_state["message"])
    

def get_chat_input():
    """获取用户聊天输入"""
    return st.chat_input("请输入你的问题...")


def stream_capture(generator, cache):
    """流式捕获函数"""
    for chunk in generator:
        cache.append(chunk)
        yield chunk
