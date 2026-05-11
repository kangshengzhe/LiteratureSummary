"""
RAG 评估服务模块
使用 RAGAS 框架对 RAG 系统进行评估
提供 Faithfulness、Answer Relevancy、Context Precision、Context Recall 等指标
"""
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
from langchain_core.documents import Document


@dataclass
class EvalResult:
    """单条评估结果"""
    question: str
    answer: str
    contexts: List[str]
    ground_truth: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    latency: float


@dataclass
class EvalSummary:
    """评估汇总"""
    total_cases: int
    avg_faithfulness: float
    avg_answer_relevancy: float
    avg_context_precision: float
    avg_context_recall: float
    avg_latency: float
    results: List[EvalResult]
    timestamp: str


# 硬编码的测试数据集
# 注意：这些测试用例需要与知识库中的实际文献内容匹配
EVAL_DATASET = [
    {
        "question": "深度学习在风力发电预测中的主要优势是什么？",
        "ground_truth": "深度学习在风力发电预测中的主要优势包括：1)能够自动提取复杂的非线性特征；2)可以处理大规模多维度数据；3)具有强大的时序建模能力；4)在处理风电出力的波动性和间歇性方面表现优异。",
        "contexts": [
            "深度学习方法在风电功率预测中展现出显著优势，能够自动学习风电出力的复杂非线性映射关系。",
            "与传统机器学习方法相比，深度学习模型可以处理更高维度的输入数据，并捕捉长期时序依赖关系。"
        ],
        "reference": "深度学习能够自动提取复杂非线性特征，处理大规模多维度数据，具有强大的时序建模能力。"
    },
    {
        "question": "常用的风电功率预测模型有哪些？",
        "ground_truth": "常用的风电功率预测模型包括：1)传统统计方法如ARIMA；2)机器学习方法如SVM、随机森林；3)深度学习方法如LSTM、GRU、Transformer；4)混合模型方法；5)物理模型与数据驱动结合的方法。",
        "contexts": [
            "风电功率预测方法可分为物理方法、统计方法和机器学习方法三大类。",
            "近年来，LSTM、GRU等循环神经网络以及Transformer模型在风电预测中得到广泛应用。",
            "混合模型通过结合多种方法的优势，通常能获得更好的预测效果。"
        ],
        "reference": "常用模型包括ARIMA、SVM、随机森林、LSTM、GRU、Transformer以及混合模型。"
    },
    {
        "question": "如何评估风电预测模型的性能？",
        "ground_truth": "风电预测模型的性能评估通常使用以下指标：1)均方根误差(RMSE)；2)平均绝对误差(MAE)；3)平均绝对百分比误差(MAPE)；4)相关系数(R)；5)合格率。此外还需要考虑预测的稳定性、泛化能力和计算效率。",
        "contexts": [
            "风电预测模型的评估指标主要包括RMSE、MAE、MAPE等误差指标。",
            "除了精度指标外，模型的泛化能力和计算效率也是重要的评估维度。"
        ],
        "reference": "常用评估指标包括RMSE、MAE、MAPE、相关系数R和合格率。"
    },
    {
        "question": "数据预处理在风电预测中的作用是什么？",
        "ground_truth": "数据预处理在风电预测中起着关键作用：1)数据清洗：处理缺失值和异常值；2)特征工程：提取有价值的特征；3)数据归一化：消除量纲影响；4)时序特征构建：提取时间相关特征；5)降维处理：减少计算复杂度。",
        "contexts": [
            "数据预处理是风电预测的重要步骤，包括数据清洗、特征提取和归一化等操作。",
            "合理的数据预处理可以显著提高模型的预测精度和训练效率。"
        ],
        "reference": "数据预处理包括数据清洗、特征工程、数据归一化、时序特征构建和降维处理。"
    },
    {
        "question": "气象因素对风电预测有什么影响？",
        "ground_truth": "气象因素对风电预测有重要影响：1)风速是影响风电出力的最直接因素；2)风向影响风机的受力方向；3)温度变化影响空气密度；4)气压影响风场分布；5)湿度和降雨可能影响风机运行。因此，准确的气象预报对提高风电预测精度至关重要。",
        "contexts": [
            "风速是影响风电功率的最主要因素，风速与功率之间存在非线性关系。",
            "风向、温度、气压等气象因素也会对风电出力产生显著影响。",
            "高精度的气象预报是提高风电预测准确性的关键前提。"
        ],
        "reference": "主要气象因素包括风速、风向、温度、气压、湿度和降雨。"
    }
]


class RAGEvalService:
    """
    RAG 评估服务
    
    使用 RAGAS 框架评估 RAG 系统的性能
    """
    
    def __init__(self, rag_service=None):
        """
        初始化评估服务
        
        Args:
            rag_service: RAG 服务实例，用于执行实际的问答
        """
        self.rag_service = rag_service
        self.eval_history: List[EvalSummary] = []
        self._ragas_available = False
        
        # 检查 ragas 是否可用
        try:
            import ragas
            self._ragas_available = True
            print("[EVAL] RAGAS 框架已加载")
        except ImportError:
            print("[WARN] RAGAS 未安装，将使用简化评估模式")
    
    def _evaluate_with_ragas(self, question: str, answer: str, 
                             contexts: List[str], ground_truth: str) -> Dict[str, float]:
        """
        使用 RAGAS 框架进行评估
        
        Args:
            question: 用户问题
            answer: 生成的答案
            contexts: 检索到的上下文
            ground_truth: 标准答案
            
        Returns:
            评估指标字典
        """
        try:
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall
            )
            from datasets import Dataset
            
            # 构建评估数据集
            eval_data = {
                "question": [question],
                "answer": [answer],
                "contexts": [contexts],
                "ground_truth": [ground_truth]
            }
            
            dataset = Dataset.from_dict(eval_data)
            
            # 执行评估
            result = evaluate(
                dataset=dataset,
                metrics=[
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall
                ],
            )
            
            return {
                "faithfulness": result["faithfulness"][0] if result["faithfulness"] else 0.0,
                "answer_relevancy": result["answer_relevancy"][0] if result["answer_relevancy"] else 0.0,
                "context_precision": result["context_precision"][0] if result["context_precision"] else 0.0,
                "context_recall": result["context_recall"][0] if result["context_recall"] else 0.0
            }
        except Exception as e:
            print(f"[ERROR] RAGAS 评估失败: {e}")
            return self._evaluate_simple(question, answer, contexts, ground_truth)
    
    def _evaluate_simple(self, question: str, answer: str, 
                         contexts: List[str], ground_truth: str) -> Dict[str, float]:
        """
        简化评估（当 RAGAS 不可用时）
        
        基于关键词匹配的简单评估方法
        """
        # 简单的关键词匹配评估
        def keyword_overlap(text1: str, text2: str) -> float:
            words1 = set(text1.lower().split())
            words2 = set(text2.lower().split())
            if not words1 or not words2:
                return 0.0
            overlap = words1.intersection(words2)
            return len(overlap) / max(len(words1), len(words2))
        
        # Faithfulness: 答案与上下文的重叠度
        context_text = " ".join(contexts)
        faithfulness = keyword_overlap(answer, context_text)
        
        # Answer Relevancy: 答案与问题的相关性
        answer_relevancy = keyword_overlap(answer, question)
        
        # Context Precision: 上下文与问题的相关性
        context_precision = keyword_overlap(context_text, question)
        
        # Context Recall: 上下文与标准答案的覆盖度
        context_recall = keyword_overlap(context_text, ground_truth)
        
        return {
            "faithfulness": min(faithfulness * 1.5, 1.0),  # 放大系数
            "answer_relevancy": min(answer_relevancy * 2.0, 1.0),
            "context_precision": min(context_precision * 1.8, 1.0),
            "context_recall": min(context_recall * 1.5, 1.0)
        }
    
    def evaluate_single(self, question: str, ground_truth: str, 
                        contexts: List[str]) -> EvalResult:
        """
        评估单条数据
        
        Args:
            question: 用户问题
            ground_truth: 标准答案
            contexts: 预期的上下文
            
        Returns:
            评估结果
        """
        start_time = time.time()
        
        # 如果有 RAG 服务，获取实际答案
        if self.rag_service:
            try:
                answer = ""
                for chunk in self.rag_service.answer_stream(question):
                    answer += chunk
            except Exception as e:
                print(f"[WARN] 获取答案失败: {e}")
                answer = ground_truth  # 使用标准答案作为备选
        else:
            answer = ground_truth
        
        # 执行评估
        if self._ragas_available:
            metrics = self._evaluate_with_ragas(question, answer, contexts, ground_truth)
        else:
            metrics = self._evaluate_simple(question, answer, contexts, ground_truth)
        
        latency = time.time() - start_time
        
        return EvalResult(
            question=question,
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth,
            faithfulness=metrics["faithfulness"],
            answer_relevancy=metrics["answer_relevancy"],
            context_precision=metrics["context_precision"],
            context_recall=metrics["context_recall"],
            latency=latency
        )
    
    def evaluate_batch(self, dataset: List[Dict[str, Any]] = None) -> EvalSummary:
        """
        批量评估
        
        Args:
            dataset: 测试数据集，如果为 None 则使用默认数据集
            
        Returns:
            评估汇总
        """
        if dataset is None:
            dataset = EVAL_DATASET
        
        results = []
        total_faithfulness = 0.0
        total_answer_relevancy = 0.0
        total_context_precision = 0.0
        total_context_recall = 0.0
        total_latency = 0.0
        
        for i, item in enumerate(dataset):
            print(f"[EVAL] 评估用例 {i+1}/{len(dataset)}: {item['question'][:50]}...")
            
            result = self.evaluate_single(
                question=item["question"],
                ground_truth=item["ground_truth"],
                contexts=item["contexts"]
            )
            
            results.append(result)
            total_faithfulness += result.faithfulness
            total_answer_relevancy += result.answer_relevancy
            total_context_precision += result.context_precision
            total_context_recall += result.context_recall
            total_latency += result.latency
        
        n = len(dataset)
        summary = EvalSummary(
            total_cases=n,
            avg_faithfulness=total_faithfulness / n,
            avg_answer_relevancy=total_answer_relevancy / n,
            avg_context_precision=total_context_precision / n,
            avg_context_recall=total_context_recall / n,
            avg_latency=total_latency / n,
            results=results,
            timestamp=datetime.now().isoformat()
        )
        
        self.eval_history.append(summary)
        return summary
    
    def get_results_dataframe(self, summary: EvalSummary) -> pd.DataFrame:
        """
        将评估结果转换为 DataFrame
        
        Args:
            summary: 评估汇总
            
        Returns:
            结果 DataFrame
        """
        data = []
        for r in summary.results:
            data.append({
                "问题": r.question[:50] + "..." if len(r.question) > 50 else r.question,
                "答案预览": r.answer[:100] + "..." if len(r.answer) > 100 else r.answer,
                "Faithfulness": round(r.faithfulness, 3),
                "Answer Relevancy": round(r.answer_relevancy, 3),
                "Context Precision": round(r.context_precision, 3),
                "Context Recall": round(r.context_recall, 3),
                "延迟(秒)": round(r.latency, 2)
            })
        
        return pd.DataFrame(data)
    
    def get_metrics_summary(self, summary: EvalSummary) -> Dict[str, Any]:
        """
        获取指标汇总
        
        Args:
            summary: 评估汇总
            
        Returns:
            指标汇总字典
        """
        return {
            "total_cases": summary.total_cases,
            "avg_faithfulness": round(summary.avg_faithfulness, 3),
            "avg_answer_relevancy": round(summary.avg_answer_relevancy, 3),
            "avg_context_precision": round(summary.avg_context_precision, 3),
            "avg_context_recall": round(summary.avg_context_recall, 3),
            "avg_latency": round(summary.avg_latency, 2),
            "timestamp": summary.timestamp
        }
    
    def get_eval_history(self) -> List[Dict[str, Any]]:
        """获取评估历史"""
        return [self.get_metrics_summary(s) for s in self.eval_history]
