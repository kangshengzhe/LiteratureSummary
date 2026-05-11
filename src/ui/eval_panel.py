"""
RAG 评估面板模块
提供 RAG 系统评估的 UI 界面
"""
import streamlit as st
import pandas as pd
from src.services.rag_eval_service import RAGEvalService


def get_eval_service(rag_service=None) -> RAGEvalService:
    """获取评估服务实例"""
    if "eval_service" not in st.session_state:
        st.session_state["eval_service"] = RAGEvalService(rag_service)
    return st.session_state["eval_service"]


def render_metrics_card(label: str, value: float, delta: float = None):
    """渲染指标卡片"""
    color = "green" if value >= 0.7 else "orange" if value >= 0.5 else "red"
    st.metric(
        label=label,
        value=f"{value:.3f}",
        delta=f"{delta:.3f}" if delta is not None else None,
        delta_color="normal" if delta is None else ("normal" if delta >= 0 else "inverse")
    )


def render_metrics_overview(summary):
    """渲染指标概览"""
    st.subheader("📊 评估指标概览")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        render_metrics_card("Faithfulness", summary.avg_faithfulness)
    with col2:
        render_metrics_card("Answer Relevancy", summary.avg_answer_relevancy)
    with col3:
        render_metrics_card("Context Precision", summary.avg_context_precision)
    with col4:
        render_metrics_card("Context Recall", summary.avg_context_recall)
    
    st.caption(f"评估用例数: {summary.total_cases} | 平均延迟: {summary.avg_latency:.2f}秒")


def render_metrics_charts(summary):
    """渲染指标图表"""
    st.subheader("📈 指标可视化")
    
    tab1, tab2 = st.tabs(["柱状图", "雷达图"])
    
    with tab1:
        # 柱状图数据
        chart_data = pd.DataFrame({
            "指标": ["Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall"],
            "分数": [
                summary.avg_faithfulness,
                summary.avg_answer_relevancy,
                summary.avg_context_precision,
                summary.avg_context_recall
            ]
        })
        st.bar_chart(chart_data.set_index("指标"), height=300)
    
    with tab2:
        # 雷达图（使用折线图模拟）
        import math
        
        categories = ["Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall"]
        values = [
            summary.avg_faithfulness,
            summary.avg_answer_relevancy,
            summary.avg_context_precision,
            summary.avg_context_recall
        ]
        
        # 创建雷达图数据
        radar_data = pd.DataFrame({
            "指标": categories,
            "分数": values
        })
        
        st.markdown("**RAG 系统性能雷达图**")
        
        # 使用表格展示
        for cat, val in zip(categories, values):
            bar_length = int(val * 20)
            bar = "█" * bar_length + "░" * (20 - bar_length)
            color = "🟢" if val >= 0.7 else "🟡" if val >= 0.5 else "🔴"
            st.text(f"{color} {cat}: [{bar}] {val:.3f}")


def render_detailed_results(summary):
    """渲染详细结果"""
    st.subheader("📋 详细评估结果")
    
    eval_service = get_eval_service()
    df = eval_service.get_results_dataframe(summary)
    
    # 设置样式
    def highlight_score(val):
        if isinstance(val, (int, float)):
            if val >= 0.7:
                return 'background-color: #d4edda'
            elif val >= 0.5:
                return 'background-color: #fff3cd'
            else:
                return 'background-color: #f8d7da'
        return ''
    
    # 应用样式
    styled_df = df.style.applymap(
        highlight_score,
        subset=["Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall"]
    )
    
    st.dataframe(styled_df, use_container_width=True)
    
    # 展开查看单条详情
    with st.expander("查看单条评估详情"):
        for i, result in enumerate(summary.results):
            st.markdown(f"---")
            st.markdown(f"**用例 {i+1}:** {result.question}")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**生成答案:**")
                st.info(result.answer[:500] + "..." if len(result.answer) > 500 else result.answer)
            with col2:
                st.markdown("**标准答案:**")
                st.success(result.ground_truth)
            
            st.markdown("**检索上下文:**")
            for j, ctx in enumerate(result.contexts):
                st.text(f"上下文 {j+1}: {ctx[:200]}..." if len(ctx) > 200 else f"上下文 {j+1}: {ctx}")


def render_eval_panel(rag_service=None):
    """
    渲染评估面板
    
    Args:
        rag_service: RAG 服务实例
    """
    st.header("📊 RAG 系统评估")
    
    # 评估说明
    with st.expander("ℹ️ 评估说明", expanded=False):
        st.markdown("""
        **RAGAS 评估指标说明：**
        
        | 指标 | 说明 | 理想值 |
        |------|------|--------|
        | **Faithfulness** | 答案是否忠实于检索到的上下文，检测幻觉 | ≥ 0.7 |
        | **Answer Relevancy** | 答案与问题的相关程度 | ≥ 0.7 |
        | **Context Precision** | 检索到的上下文中有多少是相关的 | ≥ 0.7 |
        | **Context Recall** | 相关上下文是否都被检索到了 | ≥ 0.7 |
        
        **评估流程：**
        1. 使用预设的测试问题
        2. 从知识库检索相关文档
        3. 使用 LLM 生成答案
        4. 使用 RAGAS 框架评估各项指标
        
        **注意：** 评估过程会调用 LLM API，可能需要一定时间和费用。
        """)
    
    # 获取评估服务
    eval_service = get_eval_service(rag_service)
    
    # 评估控制
    st.subheader("🎯 评估控制")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        run_all = st.button("🚀 运行全部评估", type="primary", use_container_width=True)
    with col2:
        run_single = st.button("📝 运行单条评估", use_container_width=True)
    with col3:
        clear_results = st.button("🗑️ 清除结果", use_container_width=True)
    
    # 处理清除结果
    if clear_results:
        if "eval_summary" in st.session_state:
            del st.session_state["eval_summary"]
        st.success("评估结果已清除")
        st.rerun()
    
    # 处理运行全部评估
    if run_all:
        with st.spinner("正在运行评估，请稍候..."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # 模拟进度更新
            import time
            for i in range(100):
                time.sleep(0.05)
                progress_bar.progress(i + 1)
                if i < 20:
                    status_text.text("正在初始化评估...")
                elif i < 50:
                    status_text.text("正在检索文档...")
                elif i < 80:
                    status_text.text("正在生成答案...")
                else:
                    status_text.text("正在计算指标...")
            
            # 执行评估
            summary = eval_service.evaluate_batch()
            st.session_state["eval_summary"] = summary
            
            status_text.text("评估完成！")
            progress_bar.progress(100)
        
        st.success(f"评估完成！共评估 {summary.total_cases} 个用例")
    
    # 处理运行单条评估
    if run_single:
        st.session_state["show_single_eval"] = True
    
    # 单条评估界面
    if st.session_state.get("show_single_eval", False):
        st.subheader("📝 单条评估")
        
        from src.services.rag_eval_service import EVAL_DATASET
        
        # 选择测试用例
        selected_idx = st.selectbox(
            "选择测试用例",
            range(len(EVAL_DATASET)),
            format_func=lambda x: f"用例 {x+1}: {EVAL_DATASET[x]['question'][:50]}..."
        )
        
        if st.button("执行评估"):
            with st.spinner("正在评估..."):
                item = EVAL_DATASET[selected_idx]
                result = eval_service.evaluate_single(
                    question=item["question"],
                    ground_truth=item["ground_truth"],
                    contexts=item["contexts"]
                )
                
                # 显示结果
                st.markdown(f"**问题:** {result.question}")
                st.markdown(f"**生成答案:** {result.answer}")
                st.markdown(f"**标准答案:** {result.ground_truth}")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Faithfulness", f"{result.faithfulness:.3f}")
                with col2:
                    st.metric("Answer Relevancy", f"{result.answer_relevancy:.3f}")
                with col3:
                    st.metric("Context Precision", f"{result.context_precision:.3f}")
                with col4:
                    st.metric("Context Recall", f"{result.context_recall:.3f}")
        
        if st.button("关闭"):
            st.session_state["show_single_eval"] = False
            st.rerun()
    
    # 显示评估结果
    if "eval_summary" in st.session_state:
        summary = st.session_state["eval_summary"]
        
        st.markdown("---")
        render_metrics_overview(summary)
        
        st.markdown("---")
        render_metrics_charts(summary)
        
        st.markdown("---")
        render_detailed_results(summary)
        
        # 导出结果
        st.markdown("---")
        st.subheader("💾 导出结果")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # 导出为 CSV
            eval_service = get_eval_service()
            df = eval_service.get_results_dataframe(summary)
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 下载 CSV",
                data=csv,
                file_name=f"rag_eval_{summary.timestamp[:10]}.csv",
                mime="text/csv"
            )
        
        with col2:
            # 导出为 JSON
            import json
            metrics = eval_service.get_metrics_summary(summary)
            json_str = json.dumps(metrics, ensure_ascii=False, indent=2)
            st.download_button(
                label="📥 下载 JSON",
                data=json_str,
                file_name=f"rag_eval_{summary.timestamp[:10]}.json",
                mime="application/json"
            )
    
    # 评估历史
    if eval_service.eval_history:
        st.markdown("---")
        st.subheader("📜 评估历史")
        
        history_data = []
        for i, h in enumerate(eval_service.eval_history):
            history_data.append({
                "序号": i + 1,
                "时间": h.timestamp[:19],
                "用例数": h.total_cases,
                "Faithfulness": f"{h.avg_faithfulness:.3f}",
                "Answer Relevancy": f"{h.avg_answer_relevancy:.3f}",
                "Context Precision": f"{h.avg_context_precision:.3f}",
                "Context Recall": f"{h.avg_context_recall:.3f}",
                "平均延迟": f"{h.avg_latency:.2f}秒"
            })
        
        st.dataframe(pd.DataFrame(history_data), use_container_width=True)
