"""
RAG 评估模块测试
"""
import pytest
from unittest.mock import MagicMock, patch


def test_rag_eval_service_import():
    """测试评估服务导入"""
    from src.services.rag_eval_service import RAGEvalService
    assert RAGEvalService is not None


def test_rag_eval_service_creation():
    """测试评估服务创建"""
    from src.services.rag_eval_service import RAGEvalService
    eval_service = RAGEvalService()
    assert eval_service is not None
    assert eval_service.rag_service is None


def test_rag_eval_service_with_rag():
    """测试评估服务带 RAG 服务创建"""
    from src.services.rag_eval_service import RAGEvalService
    mock_rag = MagicMock()
    eval_service = RAGEvalService(rag_service=mock_rag)
    assert eval_service.rag_service is mock_rag


def test_eval_dataset_exists():
    """测试评估数据集存在"""
    from src.services.rag_eval_service import EVAL_DATASET
    assert isinstance(EVAL_DATASET, list)
    assert len(EVAL_DATASET) > 0


def test_eval_dataset_structure():
    """测试评估数据集结构"""
    from src.services.rag_eval_service import EVAL_DATASET
    
    for item in EVAL_DATASET:
        assert "question" in item
        assert "ground_truth" in item
        assert "contexts" in item
        assert isinstance(item["contexts"], list)
        assert len(item["contexts"]) > 0


def test_eval_result_dataclass():
    """测试评估结果数据类"""
    from src.services.rag_eval_service import EvalResult
    
    result = EvalResult(
        question="测试问题",
        answer="测试答案",
        contexts=["上下文1"],
        ground_truth="标准答案",
        faithfulness=0.8,
        answer_relevancy=0.9,
        context_precision=0.7,
        context_recall=0.85,
        latency=1.5
    )
    
    assert result.question == "测试问题"
    assert result.faithfulness == 0.8


def test_eval_summary_dataclass():
    """测试评估汇总数据类"""
    from src.services.rag_eval_service import EvalSummary
    
    summary = EvalSummary(
        total_cases=5,
        avg_faithfulness=0.8,
        avg_answer_relevancy=0.9,
        avg_context_precision=0.7,
        avg_context_recall=0.85,
        avg_latency=1.5,
        results=[],
        timestamp="2024-01-01T00:00:00"
    )
    
    assert summary.total_cases == 5
    assert summary.avg_faithfulness == 0.8


def test_evaluate_simple_method():
    """测试简化评估方法"""
    from src.services.rag_eval_service import RAGEvalService
    
    eval_service = RAGEvalService()
    eval_service._ragas_available = False  # 强制使用简化评估
    
    metrics = eval_service._evaluate_simple(
        question="什么是深度学习？",
        answer="深度学习是机器学习的一个分支",
        contexts=["深度学习是人工智能的一个子领域"],
        ground_truth="深度学习是机器学习的分支，使用神经网络"
    )
    
    assert "faithfulness" in metrics
    assert "answer_relevancy" in metrics
    assert "context_precision" in metrics
    assert "context_recall" in metrics
    assert all(0 <= v <= 1 for v in metrics.values())


def test_get_metrics_summary():
    """测试获取指标汇总"""
    from src.services.rag_eval_service import RAGEvalService, EvalSummary
    
    eval_service = RAGEvalService()
    
    summary = EvalSummary(
        total_cases=2,
        avg_faithfulness=0.8,
        avg_answer_relevancy=0.9,
        avg_context_precision=0.7,
        avg_context_recall=0.85,
        avg_latency=1.5,
        results=[],
        timestamp="2024-01-01T00:00:00"
    )
    
    metrics = eval_service.get_metrics_summary(summary)
    
    assert metrics["total_cases"] == 2
    assert metrics["avg_faithfulness"] == 0.8
    assert "timestamp" in metrics


def test_get_results_dataframe():
    """测试获取结果 DataFrame"""
    import pandas as pd
    from src.services.rag_eval_service import RAGEvalService, EvalSummary, EvalResult
    
    eval_service = RAGEvalService()
    
    result = EvalResult(
        question="测试问题",
        answer="测试答案",
        contexts=["上下文1"],
        ground_truth="标准答案",
        faithfulness=0.8,
        answer_relevancy=0.9,
        context_precision=0.7,
        context_recall=0.85,
        latency=1.5
    )
    
    summary = EvalSummary(
        total_cases=1,
        avg_faithfulness=0.8,
        avg_answer_relevancy=0.9,
        avg_context_precision=0.7,
        avg_context_recall=0.85,
        avg_latency=1.5,
        results=[result],
        timestamp="2024-01-01T00:00:00"
    )
    
    df = eval_service.get_results_dataframe(summary)
    
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert "Faithfulness" in df.columns


def test_eval_history():
    """测试评估历史"""
    from src.services.rag_eval_service import RAGEvalService, EvalSummary
    
    eval_service = RAGEvalService()
    
    # 初始历史为空
    assert eval_service.get_eval_history() == []
    
    # 添加一个评估记录
    summary = EvalSummary(
        total_cases=1,
        avg_faithfulness=0.8,
        avg_answer_relevancy=0.9,
        avg_context_precision=0.7,
        avg_context_recall=0.85,
        avg_latency=1.5,
        results=[],
        timestamp="2024-01-01T00:00:00"
    )
    
    eval_service.eval_history.append(summary)
    
    history = eval_service.get_eval_history()
    assert len(history) == 1
    assert history[0]["total_cases"] == 1
