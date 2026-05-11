"""
RAG 增强模块
提供高级 RAG 功能，展示 AI/ML 工程能力
包括：查询改写、上下文压缩、混合检索等
"""
import os
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from src.config.settings import get_settings


class QueryRewriter:
    """
    查询改写器
    通过 LLM 对用户查询进行改写，提高检索效果
    """
    
    def __init__(self, llm=None):
        self.llm = llm
        self._prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个查询改写专家。你的任务是将用户的问题改写成更适合检索的形式。

改写规则：
1. 保留原始问题的核心意图
2. 添加相关同义词和扩展词
3. 将模糊问题具体化
4. 将复杂问题拆分成子问题

请输出3个不同版本的改写查询，每行一个。"""),
            ("human", "原始问题：{query}")
        ])
    
    def rewrite(self, query: str) -> List[str]:
        """
        改写查询
        
        Args:
            query: 原始查询
            
        Returns:
            改写后的查询列表（包含原始查询）
        """
        if not self.llm:
            return [query]
        
        try:
            messages = self._prompt.format_messages(query=query)
            response = self.llm.invoke(messages)
            
            # 解析改写结果
            rewritten = response.content.strip().split('\n')
            rewritten = [q.strip() for q in rewritten if q.strip()]
            
            # 确保包含原始查询
            if query not in rewritten:
                rewritten.insert(0, query)
            
            return rewritten[:3]  # 最多返回3个版本
        except Exception as e:
            print(f"[WARN] 查询改写失败: {e}")
            return [query]


class ContextCompressor:
    """
    上下文压缩器
    对检索到的文档进行压缩，只保留与查询最相关的部分
    """
    
    def __init__(self, llm=None):
        self.llm = llm
        self._prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个文档压缩专家。请从给定的文档片段中提取与问题最相关的内容。

要求：
1. 只保留与问题直接相关的句子和段落
2. 保持原文表述，不要改写
3. 如果文档与问题无关，返回"无关"
4. 输出长度控制在原文的50%以内"""),
            ("human", "问题：{query}\n\n文档内容：{document}")
        ])
    
    def compress(self, query: str, documents: List[Document]) -> List[Document]:
        """
        压缩文档列表
        
        Args:
            query: 用户查询
            documents: 文档列表
            
        Returns:
            压缩后的文档列表
        """
        if not self.llm or not documents:
            return documents
        
        compressed_docs = []
        
        for doc in documents:
            try:
                messages = self._prompt.format_messages(
                    query=query,
                    document=doc.page_content[:2000]  # 限制输入长度
                )
                response = self.llm.invoke(messages)
                
                compressed_content = response.content.strip()
                
                # 过滤掉无关文档
                if compressed_content and compressed_content != "无关":
                    compressed_doc = Document(
                        page_content=compressed_content,
                        metadata=doc.metadata
                    )
                    compressed_docs.append(compressed_doc)
                    
            except Exception as e:
                print(f"[WARN] 文档压缩失败: {e}")
                # 压缩失败时保留原文档
                compressed_docs.append(doc)
        
        return compressed_docs


class HybridRetriever:
    """
    混合检索器
    结合向量检索和关键词检索，提高召回率
    """
    
    def __init__(self, vector_store, bm25_retriever=None):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Document]:
        """
        混合检索
        
        Args:
            query: 查询文本
            top_k: 返回文档数量
            
        Returns:
            检索结果列表
        """
        # 向量检索
        vector_docs = self.vector_store.similarity_search(query, k=top_k)
        
        # BM25检索（如果可用）
        bm25_docs = []
        if self.bm25_retriever:
            try:
                bm25_docs = self.bm25_retriever.invoke(query)[:top_k]
            except Exception as e:
                print(f"[WARN] BM25检索失败: {e}")
        
        # 合并结果（简单去重）
        seen_contents = set()
        merged_docs = []
        
        for doc in vector_docs + bm25_docs:
            content_hash = hash(doc.page_content[:100])
            if content_hash not in seen_contents:
                seen_contents.add(content_hash)
                merged_docs.append(doc)
        
        return merged_docs[:top_k]


class RAGEvaluator:
    """
    RAG 评估器
    提供检索和生成质量的评估指标
    """
    
    @staticmethod
    def calculate_retrieval_precision(retrieved_docs: List[Document], 
                                     relevant_docs: List[str]) -> float:
        """
        计算检索精确率
        
        Args:
            retrieved_docs: 检索到的文档列表
            relevant_docs: 相关文档的来源列表
            
        Returns:
            精确率 (0-1)
        """
        if not retrieved_docs:
            return 0.0
        
        relevant_count = 0
        for doc in retrieved_docs:
            source = doc.metadata.get("source", "")
            if source in relevant_docs:
                relevant_count += 1
        
        return relevant_count / len(retrieved_docs)
    
    @staticmethod
    def calculate_retrieval_recall(retrieved_docs: List[Document],
                                   relevant_docs: List[str]) -> float:
        """
        计算检索召回率
        
        Args:
            retrieved_docs: 检索到的文档列表
            relevant_docs: 相关文档的来源列表
            
        Returns:
            召回率 (0-1)
        """
        if not relevant_docs:
            return 0.0
        
        retrieved_sources = set()
        for doc in retrieved_docs:
            source = doc.metadata.get("source", "")
            if source:
                retrieved_sources.add(source)
        
        relevant_set = set(relevant_docs)
        found_relevant = retrieved_sources.intersection(relevant_set)
        
        return len(found_relevant) / len(relevant_set)
    
    @staticmethod
    def calculate_context_relevance(context: str, query: str) -> float:
        """
        计算上下文相关性（简单的关键词匹配）
        
        Args:
            context: 上下文文本
            query: 查询文本
            
        Returns:
            相关性分数 (0-1)
        """
        # 简单的关键词匹配
        query_words = set(query.lower().split())
        context_words = set(context.lower().split())
        
        if not query_words:
            return 0.0
        
        matching_words = query_words.intersection(context_words)
        return len(matching_words) / len(query_words)


class EnhancedRAGPipeline:
    """
    增强 RAG 管道
    集成查询改写、上下文压缩、混合检索等高级功能
    """
    
    def __init__(self, base_rag_service):
        self.base_rag = base_rag_service
        self.query_rewriter = QueryRewriter(llm=base_rag_service.llm)
        self.context_compressor = ContextCompressor(llm=base_rag_service.llm)
        self.evaluator = RAGEvaluator()
        
    def answer_with_enhancements(self, query: str, 
                                  use_query_rewrite: bool = True,
                                  use_context_compression: bool = True) -> Dict[str, Any]:
        """
        使用增强功能回答问题
        
        Args:
            query: 用户查询
            use_query_rewrite: 是否使用查询改写
            use_context_compression: 是否使用上下文压缩
            
        Returns:
            包含答案和元数据的字典
        """
        result = {
            "original_query": query,
            "rewritten_queries": [],
            "retrieved_docs_count": 0,
            "compressed_docs_count": 0,
            "answer": "",
            "sources": []
        }
        
        # 1. 查询改写
        queries = [query]
        if use_query_rewrite:
            queries = self.query_rewriter.rewrite(query)
            result["rewritten_queries"] = queries[1:]  # 不包含原始查询
        
        # 2. 检索文档
        all_docs = []
        for q in queries:
            docs = self.base_rag.get_retrieved_docs_with_cache(q, top_k=5)
            all_docs.extend(docs)
        
        # 去重
        seen = set()
        unique_docs = []
        for doc in all_docs:
            content_hash = hash(doc.page_content[:100])
            if content_hash not in seen:
                seen.add(content_hash)
                unique_docs.append(doc)
        
        result["retrieved_docs_count"] = len(unique_docs)
        
        # 3. 上下文压缩
        if use_context_compression and len(unique_docs) > 3:
            compressed_docs = self.context_compressor.compress(query, unique_docs)
            result["compressed_docs_count"] = len(compressed_docs)
        else:
            compressed_docs = unique_docs
        
        # 4. 生成答案
        context = self.base_rag.format_docs(compressed_docs)
        sources = self.base_rag._extract_sources(compressed_docs)
        result["sources"] = sources
        
        # 使用流式生成
        result["answer_generator"] = self.base_rag.answer_stream(query)
        
        return result
