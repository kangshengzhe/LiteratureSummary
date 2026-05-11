"""
RAG 评估模块
提供 RAG 系统性能评估功能
"""
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime


@dataclass
class RetrievalMetrics:
    """检索评估指标"""
    precision: float  # 精确率
    recall: float     # 召回率
    f1_score: float   # F1分数
    latency: float    # 检索延迟（秒）
    doc_count: int    # 返回文档数量


@dataclass
class GenerationMetrics:
    """生成评估指标"""
    relevance_score: float    # 相关性分数
    coherence_score: float    # 连贯性分数
    latency: float           # 生成延迟（秒）
    token_count: int         # 生成token数量


@dataclass
class RAGEvaluationResult:
    """RAG 评估结果"""
    query: str
    retrieval_metrics: RetrievalMetrics
    generation_metrics: GenerationMetrics
    total_latency: float
    timestamp: str


class RAGSystemEvaluator:
    """RAG 系统评估器"""
    
    def __init__(self, rag_service):
        self.rag_service = rag_service
        self.evaluation_history: List[RAGEvaluationResult] = []
    
    def evaluate_retrieval(self, query: str, 
                          ground_truth_sources: List[str] = None) -> RetrievalMetrics:
        """
        评估检索性能
        
        Args:
            query: 查询文本
            ground_truth_sources: 真实相关文档来源（可选）
            
        Returns:
            检索评估指标
        """
        start_time = time.time()
        
        # 执行检索
        docs = self.rag_service.get_retrieved_docs_with_cache(query)
        
        latency = time.time() - start_time
        doc_count = len(docs)
        
        # 计算精确率和召回率（如果有真实标签）
        precision = 0.0
        recall = 0.0
        f1_score = 0.0
        
        if ground_truth_sources:
            retrieved_sources = set()
            for doc in docs:
                source = doc.metadata.get("source", "")
                if source:
                    retrieved_sources.add(source)
            
            relevant_set = set(ground_truth_sources)
            
            # 精确率
            if retrieved_sources:
                relevant_retrieved = retrieved_sources.intersection(relevant_set)
                precision = len(relevant_retrieved) / len(retrieved_sources)
            
            # 召回率
            if relevant_set:
                relevant_retrieved = retrieved_sources.intersection(relevant_set)
                recall = len(relevant_retrieved) / len(relevant_set)
            
            # F1分数
            if precision + recall > 0:
                f1_score = 2 * (precision * recall) / (precision + recall)
        
        return RetrievalMetrics(
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            latency=latency,
            doc_count=doc_count
        )
    
    def evaluate_generation(self, query: str, 
                           generated_answer: str,
                           context: str = None) -> GenerationMetrics:
        """
        评估生成性能
        
        Args:
            query: 查询文本
            generated_answer: 生成的答案
            context: 上下文（可选）
            
        Returns:
            生成评估指标
        """
        start_time = time.time()
        
        # 简单的相关性评估（基于关键词匹配）
        query_words = set(query.lower().split())
        answer_words = set(generated_answer.lower().split())
        
        if query_words:
            relevant_words = query_words.intersection(answer_words)
            relevance_score = len(relevant_words) / len(query_words)
        else:
            relevance_score = 0.0
        
        # 简单的连贯性评估（基于句子长度和标点）
        sentences = generated_answer.split('。')
        if sentences:
            avg_sentence_length = sum(len(s) for s in sentences) / len(sentences)
            # 假设平均句子长度在10-50之间为连贯
            coherence_score = min(1.0, max(0.0, (avg_sentence_length - 10) / 40))
        else:
            coherence_score = 0.0
        
        latency = time.time() - start_time
        
        # 估算token数量（简单按字符数/2）
        token_count = len(generated_answer) // 2
        
        return GenerationMetrics(
            relevance_score=relevance_score,
            coherence_score=coherence_score,
            latency=latency,
            token_count=token_count
        )
    
    def run_evaluation(self, query: str, 
                      ground_truth_sources: List[str] = None) -> RAGEvaluationResult:
        """
        运行完整评估
        
        Args:
            query: 查询文本
            ground_truth_sources: 真实相关文档来源（可选）
            
        Returns:
            评估结果
        """
        total_start = time.time()
        
        # 评估检索
        retrieval_metrics = self.evaluate_retrieval(query, ground_truth_sources)
        
        # 获取生成答案
        docs = self.rag_service.get_retrieved_docs_with_cache(query)
        context = self.rag_service.format_docs(docs)
        
        # 生成答案（简化版，实际应该使用流式生成）
        answer = ""
        for chunk in self.rag_service.answer_stream(query):
            answer += chunk
        
        # 评估生成
        generation_metrics = self.evaluate_generation(query, answer, context)
        
        total_latency = time.time() - total_start
        
        result = RAGEvaluationResult(
            query=query,
            retrieval_metrics=retrieval_metrics,
            generation_metrics=generation_metrics,
            total_latency=total_latency,
            timestamp=datetime.now().isoformat()
        )
        
        self.evaluation_history.append(result)
        
        return result
    
    def batch_evaluate(self, test_cases: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        批量评估
        
        Args:
            test_cases: 测试用例列表，每个包含 query 和可选的 ground_truth_sources
            
        Returns:
            批量评估结果
        """
        results = []
        
        for i, test_case in enumerate(test_cases):
            query = test_case["query"]
            ground_truth = test_case.get("ground_truth_sources")
            
            print(f"[EVAL] 评估用例 {i+1}/{len(test_cases)}: {query[:50]}...")
            
            result = self.run_evaluation(query, ground_truth)
            results.append(result)
        
        # 计算平均指标
        avg_retrieval_latency = sum(r.retrieval_metrics.latency for r in results) / len(results)
        avg_generation_latency = sum(r.generation_metrics.latency for r in results) / len(results)
        avg_total_latency = sum(r.total_latency for r in results) / len(results)
        
        avg_precision = sum(r.retrieval_metrics.precision for r in results) / len(results)
        avg_recall = sum(r.retrieval_metrics.recall for r in results) / len(results)
        avg_f1 = sum(r.retrieval_metrics.f1_score for r in results) / len(results)
        
        return {
            "total_cases": len(test_cases),
            "average_metrics": {
                "retrieval_latency": avg_retrieval_latency,
                "generation_latency": avg_generation_latency,
                "total_latency": avg_total_latency,
                "precision": avg_precision,
                "recall": avg_recall,
                "f1_score": avg_f1
            },
            "detailed_results": results
        }
    
    def get_evaluation_summary(self) -> Dict[str, Any]:
        """获取评估摘要"""
        if not self.evaluation_history:
            return {"message": "暂无评估记录"}
        
        total_cases = len(self.evaluation_history)
        
        avg_retrieval_latency = sum(
            r.retrieval_metrics.latency for r in self.evaluation_history
        ) / total_cases
        
        avg_generation_latency = sum(
            r.generation_metrics.latency for r in self.evaluation_history
        ) / total_cases
        
        avg_precision = sum(
            r.retrieval_metrics.precision for r in self.evaluation_history
        ) / total_cases
        
        avg_recall = sum(
            r.retrieval_metrics.recall for r in self.evaluation_history
        ) / total_cases
        
        return {
            "total_evaluations": total_cases,
            "average_retrieval_latency": avg_retrieval_latency,
            "average_generation_latency": avg_generation_latency,
            "average_precision": avg_precision,
            "average_recall": avg_recall,
            "last_evaluation": self.evaluation_history[-1].timestamp
        }
