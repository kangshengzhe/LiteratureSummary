"""
性能监控模块
功能：模型信息展示和性能监控
"""
import streamlit as st


class PerformanceMonitor:
    """性能监控器"""
    
    def __init__(self, rag_service):
        self.rag = rag_service
    
    def display_model_info(self):
        """显示模型信息"""
        try:
            embed_info = self.rag.vs.get_embedding_info()
            if "error" not in embed_info:
                st.sidebar.divider()
                st.sidebar.subheader("🔧 模型信息")
                st.sidebar.caption(f"嵌入模型: {embed_info.get('model_path', 'N/A')}")
                st.sidebar.caption(f"向量维度: {embed_info.get('model_dimension', 'N/A')}")
                st.sidebar.caption(f"模型类型: {embed_info.get('model_type', 'N/A')}")
        except Exception:
            pass


def setup_performance_panel(rag_service):
    """设置性能监控面板"""
    monitor = PerformanceMonitor(rag_service)
    monitor.display_model_info()


def display_query_performance(rag_service, messages):
    """显示查询性能（简化版）"""
    pass


def test_cache_performance(rag_service):
    """测试缓存性能（缓存已删除，此功能已禁用）"""
    pass
