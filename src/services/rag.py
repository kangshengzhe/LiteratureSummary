"""
RAG (检索增强生成) 服务模块

【面试讲解要点】
这是整个项目的核心模块，实现了完整的 RAG 管道：
1. 文档检索：从向量数据库中检索与用户问题相关的文档
2. 重排序：使用阿里云 qwen3-rerank 对检索结果重排序，提高准确率
3. 答案生成：将检索到的文档作为上下文，输入给 LLM 生成回答

RAG 的核心思想是：让 LLM 基于检索到的真实文档回答问题，而不是依赖模型自身的知识，
这样可以减少幻觉（hallucination），并且回答可以引用来源。
"""
import os
import sys
import time
from typing import List, Generator

import urllib3
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatTongyi

from src.config.settings import get_settings
from src.services.vector_stores import VectorStoreService
from src.services.rerank_service import RerankService
from src.services.literature_summarizer import LiteratureSummarizer

# 修复阿里云API中文编码问题（urllib3 默认会解压响应，但阿里云 API 返回的编码有问题）
urllib3.disable_warnings()
try:
    sys.modules['urllib3'].poolmanager.pool_classes_by_scheme['https'].ConnectionCls.encoding = 'utf-8'
except AttributeError:
    pass

# 隐藏 LangChain 的错误信息，保持输出整洁
os.environ["LANGCHAIN_HIDE_ERRORS"] = "true"


class RagService:
    """
    RAG 服务类
    
    【面试讲解】
    这个类整合了 RAG 的所有组件：
    - embedding_service: 文本向量化服务
    - vector_store: 向量数据库（ChromaDB）
    - rerank_service: 重排序服务
    - llm: 大语言模型（通义千问）
    """
    
    def __init__(self, vs=None, llm=None, embedding_service=None, rerank_service=None):
        """初始化 RAG 服务"""
        settings = get_settings()
        
        # 嵌入服务：将文本转换为向量
        self.embedding_service = embedding_service
        
        # 向量存储服务：管理向量数据库
        if vs is not None:
            self.vs = vs
        else:
            self.vs = VectorStoreService(use_local_embedding=True)
        
        # 检索器：用于从向量数据库中检索相似文档
        self.retriever = self.vs.get_retriever()
        
        # 重排序服务：对检索结果重新排序，提高准确率
        self.rerank_service = rerank_service or RerankService()
        
        # 文献摘要器：从完整文献中提取核心内容
        self.summarizer = LiteratureSummarizer()

        # LLM：大语言模型，用于生成回答
        self.llm = llm or ChatTongyi(
            model=settings.chat_model_name,
            temperature=0.4,  # 温度参数，控制回答的随机性，0.4 表示较稳定
            dashscope_api_key=settings.dashscope_api_key
        )

        # 缓存：避免频繁查询知识库信息
        self._cached_kb_info = None
        self._kb_info_timestamp = 0

    def _truncate_context_per_doc(self, context: str, max_chars: int) -> str:
        """
        按文献均分截断上下文
        
        【面试讲解】
        当检索到的文档总长度超过 LLM 的上下文限制时，需要截断。
        我采用的策略是按文献均分，确保每篇文献都有机会被 LLM 看到，
        而不是只保留前面的文献。
        """
        separator = "\n\n---\n\n"
        parts = context.split(separator)
        
        # 如果只有一篇文献，直接截断
        if len(parts) <= 1:
            if len(context) > max_chars:
                return context[:max_chars] + "\n...[truncated]"
            return context

        # 计算每篇文献的预算
        budget_per_doc = max_chars // len(parts)
        truncated = []
        for i, part in enumerate(parts):
            if len(part) > budget_per_doc:
                truncated.append(part[:budget_per_doc] + "\n...[truncated]")
            else:
                truncated.append(part)

        return separator.join(truncated)

    def format_docs(self, docs: List[Document]) -> str:
        """
        将文档列表格式化为字符串
        
        【面试讲解】
        这个方法将检索到的文档格式化为 LLM 可以理解的文本格式。
        每个文档都包含来源信息（文件名、页码），方便 LLM 引用。
        """
        if not docs:
            return "未找到相关文献内容"

        result = []
        for doc in docs:
            # 获取文档来源信息
            source_file = doc.metadata.get("source", "未知来源文献")
            page = doc.metadata.get("page", None)
            
            # 构建文档头部（包含来源信息）
            header = f"[PDF] 来源文献：{source_file}"
            if page is not None:
                header += f" (第{page}页)"
            
            result.append(f"{header}\n{doc.page_content}")

        # 用分隔符连接所有文档
        return "\n\n" + "---\n\n".join(result)

    def get_knowledge_base_info(self, force_refresh: bool = False):
        """
        获取知识库信息（文献数量和文件名列表）
        
        【面试讲解】
        这个方法会缓存知识库信息，避免每次查询都访问数据库。
        缓存有效期为 300 秒（5分钟）。
        """
        current_time = time.time()

        # 检查缓存是否有效
        if (not force_refresh and
            self._cached_kb_info is not None and
            current_time - self._kb_info_timestamp < 300):
            return self._cached_kb_info

        try:
            # 从向量数据库获取所有数据
            all_data = self.vs.vector_store.get()
            if not all_data or "metadatas" not in all_data:
                return 0, []

            # 提取唯一的文献文件名
            filename_list = []
            metadatas = all_data.get("metadatas", [])

            for metadata in metadatas:
                if isinstance(metadata, dict):
                    file_name = metadata.get("source", "未知文献")
                    if file_name and file_name not in filename_list:
                        filename_list.append(file_name)

            result = len(filename_list), filename_list

            # 更新缓存
            self._cached_kb_info = result
            self._kb_info_timestamp = current_time

            return result
        except Exception as e:
            print(f"获取知识库信息失败：{e}")
            return 0, []

    def _build_prompt(self):
        """
        构建提示词模板
        
        【面试讲解】
        提示词工程是 RAG 的关键部分。我的提示词设计包含：
        1. 角色设定：专业的科研文献助手
        2. 回答规则：基于文献、准确引用、不编造
        3. 输出格式：使用标题、表格、列表等结构化格式
        4. 引用要求：列出实际引用的文献
        """
        return ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的博士研究生科研文献助手，专精于深度学习机器学习的风力发电预测领域。请遵循以下原则：

1. 回答必须基于提供的文献内容，不可编造
2. 引用文献时必须使用完整文件名，不得使用"文献1""文献2"等编号代称
3. 对于科研数据、方法、结论要准确表述
4. 如果文献间存在矛盾，请指出
5. 在回答末尾，逐一列出你实际引用了哪些文献（完整文件名）
6. 输出格式要求（写综述、总结等长文本时严格执行）：
   - 段落长度：每个段落至少5-8句话，保持段落完整性和内容深度
   - 段落结构：每个段落围绕一个核心观点展开，段落之间用空行分隔
   - 排版规范：
     · 综述类回答必须使用三级标题结构（### 一级标题 → #### 二级标题）
     · 关键术语加粗（**术语**）
     · 对比分析使用表格（| 模型 | 优点 | 缺点 |）
     · 列举项使用有序列表或无序列表
   - 回答末尾的参考文献引用仍使用原始原则第5条

注意：文献内容中的数字编号（如第1节、第2节、[11]、[12]等）是原文自己的章节编号或参考文献号，与本文档系统无关。在引用时直接说"某文献的第X节"或"该文献的参考文献[X]"，不要简称为"文献X"。"""),
            ("human", "文献内容：\n{context}\n\n问题：{input}\n\n请基于上述文献回答：")
        ])

    def _extract_sources(self, docs: List[Document]) -> List[str]:
        """提取文档来源（去重）"""
        sources = []
        seen = set()
        for doc in docs:
            src = doc.metadata.get("source", "")
            if src and src not in seen:
                seen.add(src)
                sources.append(src)
        return sources

    def _infer_top_k(self, query: str) -> int:
        """
        根据查询内容推断返回文档数量
        
        【面试讲解】
        对于综述类、总结类的问题，需要返回更多文档以覆盖更多信息；
        对于具体问题，返回少量最相关的文档即可。
        这是一个简单的启发式规则，可以根据实际需求调整。
        """
        settings = get_settings()
        # 综述类关键词
        keywords = ["所有", "全部", "综述", "总结", "概述", "归纳",
                     "现状", "趋势", "发展", "概况", "进展",
                     "all", "review", "survey", "summary", "overview",
                     "current", "status", "landscape"]
        if any(kw in query.lower() for kw in keywords):
            return 20  # 综述类问题返回更多文档
        return settings.top_k  # 默认返回 10 个文档

    def _get_all_source_names(self) -> List[str]:
        """获取知识库中所有文献的文件名"""
        all_data = self.vs.vector_store.get(include=["metadatas"])
        names = set()
        for m in all_data.get("metadatas", []):
            if m and "source" in m:
                names.add(m["source"])
        return list(names)

    def _match_target_paper(self, query: str, source_names: List[str]):
        """
        匹配用户问题中提到的特定文献
        
        【面试讲解】
        当用户问"XXX这篇文献的主要贡献是什么"时，
        我需要识别出用户指的是哪篇文献，然后只检索该文献的内容。
        匹配算法：将文件名拆分成单词，检查有多少单词出现在用户问题中。
        """
        q = query.lower()
        
        # 范围性查询不匹配特定文献（如"所有文献的综述"）
        scope_keywords = ["所有", "全部", "每篇", "各篇", "各个", "综述",
                          "all", "every", "each", "review", "survey", "overview",
                          "总结", "概述", "归纳", "现状", "趋势", "发展",
                          "summary", "current", "status"]
        if any(kw in q for kw in scope_keywords):
            return None
        
        # 尝试匹配文献名
        for name in source_names:
            base = os.path.splitext(name)[0].lower()
            # 将文件名拆分成单词
            words = base.replace("-", " ").replace("_", " ").split()
            # 只考虑长度大于4的单词（避免误匹配）
            significant = [w for w in words if len(w) > 4]
            # 计算匹配的单词数
            match_count = sum(1 for w in significant if w in q)
            # 如果匹配的单词数超过阈值，认为是同一篇文献
            if significant and match_count >= max(2, len(significant) // 2):
                return name
        return None

    def _is_multi_paper_query(self, query: str, source_names: List[str]) -> bool:
        """
        检测是否为多篇文献比较类问题
        
        【面试讲解】
        当用户问"比较A和B两篇文献的异同"时，
        我需要识别这是多篇文献比较问题，然后检索所有相关文献。
        """
        q_lower = query.lower()
        # 比较类关键词
        multi_keywords = [
            "比较", "对比", "分别", "各篇", "每篇", "各自",
            "区别", "不同", "差异", "异同", "优缺点",
            "compare", "comparison", "difference", "contrast",
            "respectively", "each"
        ]
        if any(kw in q_lower for kw in multi_keywords):
            # 检查有多少篇文献被提及
            matched = 0
            for name in source_names:
                base = os.path.splitext(name)[0].lower()
                words = base.replace("-", " ").replace("_", " ").split()
                significant = [w for w in words if len(w) > 3]
                if any(w in q_lower for w in significant):
                    matched += 1
            # 如果提及了2篇以上，认为是多篇比较问题
            if matched >= 2:
                return True
        return False

    def _retrieve_full_summaries(self, query: str, source_names: List[str]) -> List[Document]:
        """
        多篇综合问题：取每篇匹配文献的全文摘要
        
        【面试讲解】
        对于综述类问题，我会：
        1. 识别出所有相关文献
        2. 获取每篇文献的完整摘要（如果有的话）
        3. 如果没有摘要，则合并该文献的所有文本块
        这样可以确保 LLM 看到每篇文献的完整内容。
        """
        q_lower = query.lower()

        # 判断是否为全局综述类问题
        scope_keywords = ["所有", "全部", "每篇", "各篇", "各个", "综述",
                          "all", "every", "each", "review", "survey", "overview",
                          "总结", "概述", "归纳", "现状", "趋势", "发展",
                          "summary", "current", "status"]

        if any(kw in q_lower for kw in scope_keywords):
            matched_sources = source_names[:]  # 匹配所有文献
        else:
            # 只匹配问题中提到的文献
            matched_sources = []
            for name in source_names:
                base = os.path.splitext(name)[0].lower()
                words = base.replace("-", " ").replace("_", " ").split()
                significant = [w for w in words if len(w) > 3]
                if any(w in q_lower for w in significant):
                    matched_sources.append(name)

        # 如果没有匹配到任何文献，返回所有文献
        if not matched_sources:
            matched_sources = source_names[:]

        print(f"[KB] 多篇综合模式：匹配到 {len(matched_sources)} 篇文献")

        # 获取每篇文献的摘要
        summaries = self.summarizer.summarize_all(matched_sources)

        result_docs = []
        for fname in matched_sources:
            summary = summaries.get(fname)
            if summary:
                # 使用预生成的摘要
                result_docs.append(Document(
                    page_content=summary,
                    metadata={"source": fname, "type": "full_summary"}
                ))
            else:
                # 如果没有摘要，合并该文献的所有文本块
                all_data = self.vs.vector_store.get(include=["documents", "metadatas"])
                ids = all_data.get("ids", [])
                documents = all_data.get("documents", [])
                metadatas = all_data.get("metadatas", [])
                chunks = []
                for i in range(len(ids)):
                    src = (metadatas[i] or {}).get("source", "") if i < len(metadatas) else ""
                    if src and src == fname:
                        chunks.append(Document(page_content=documents[i], metadata=metadatas[i]))
                if chunks:
                    combined = "\n\n".join([d.page_content for d in chunks])
                    result_docs.append(Document(
                        page_content=combined,
                        metadata={"source": fname, "type": "combined_chunks"}
                    ))
                    print(f"  [WARN] {fname} 无全文txt，合并 {len(chunks)} 个chunks作为替代")

        print(f"[KB] 最终提供 {len(result_docs)} 篇文献的完整摘要")
        return result_docs

    def get_retrieved_docs_with_cache(self, query: str, top_k: int = None) -> List[Document]:
        """
        获取检索文档（核心检索逻辑）
        
        【面试讲解】
        这是 RAG 的核心检索逻辑，包含三种检索策略：
        1. 指定文献检索：当用户问某篇特定文献时，只检索该文献
        2. 综合检索：当用户问综述类问题时，检索所有文献的摘要
        3. 通用检索：使用向量检索 + 重排序
        """
        settings = get_settings()
        
        if top_k is None:
            top_k = self._infer_top_k(query)

        # 获取所有文献来源
        all_sources = self._get_all_source_names()
        
        # 检查是否指名问某篇文献
        target_paper = self._match_target_paper(query, all_sources)

        # 检查是否为综述类问题
        is_broad = any(kw in query.lower() for kw in
                       ["所有", "全部", "综述", "总结", "概述", "归纳",
                        "现状", "趋势", "发展", "概况", "进展",
                        "all", "review", "survey", "summary", "overview",
                        "current", "status", "landscape"])

        # 策略1：指定文献检索
        if target_paper:
            print(f"[KB] 检测到指定文献: {target_paper}")
            # 优先尝试取整篇摘要
            summary = self.summarizer.summarize(target_paper)
            if summary:
                print(f"[KB] 取到整篇摘要 ({len(summary)}字符)")
                return [Document(
                    page_content=summary,
                    metadata={"source": target_paper, "type": "full_summary"}
                )]
            # fallback: 取该文献的所有文本块
            all_data = self.vs.vector_store.get(include=["documents", "metadatas"])
            ids = all_data.get("ids", [])
            documents = all_data.get("documents", [])
            metadatas = all_data.get("metadatas", [])

            filtered = []
            for i in range(len(ids)):
                src = (metadatas[i] or {}).get("source", "") if i < len(metadatas) else ""
                if src and src == target_paper:
                    filtered.append(Document(page_content=documents[i], metadata=metadatas[i]))

            if filtered:
                print(f"[KB] 取到 {len(filtered)} 个文本块（仅来自 {target_paper}）")
                return filtered
            print(f"[KB] 未找到匹配文本块，回退到通用检索")

        # 策略2：综合检索（综述类问题或多篇比较问题）
        if is_broad or self._is_multi_paper_query(query, all_sources):
            print("[KB] 检测到综合/多篇对比问题，使用整篇摘要模式...")
            return self._retrieve_full_summaries(query, all_sources)

        # 策略3：通用检索（向量检索 + 重排序）
        else:
            retrieval_k = settings.retrieval_k

            print(f"[KB] 执行向量检索 (k={retrieval_k})...")

            # 第一步：向量检索（召回较多候选文档）
            raw_docs = self.retriever.invoke(query, k=retrieval_k)

            # 第二步：重排序（从候选中选出最相关的）
            if self.rerank_service and len(raw_docs) > 1:
                print(f"[KB] 正在重排序 {len(raw_docs)} 个文档...")

                doc_contents = [doc.page_content for doc in raw_docs]

                rerank_results = self.rerank_service.rerank_documents(
                    query,
                    doc_contents,
                    settings.rerank_top_k
                )

                # 根据重排序结果重新排列文档
                reranked_docs = []
                for idx, score, content in rerank_results:
                    if idx < len(raw_docs):
                        original_doc = raw_docs[idx]
                        reranked_docs.append(original_doc)

                docs = reranked_docs[:top_k]
            else:
                docs = raw_docs[:top_k]

            return docs

    def answer_stream(self, query: str) -> Generator[str, None, None]:
        """
        流式回答问题
        
        【面试讲解】
        流式输出可以提升用户体验，让用户边看边等待，而不是等待全部生成完。
        实现方式：LLM 每生成一个 token 就返回给前端。
        """
        # 构建提示词模板
        prompt = self._build_prompt()

        # 检索相关文档
        docs = self.get_retrieved_docs_with_cache(query)

        # 格式化文档为上下文
        context = self.format_docs(docs)
        
        # 截断过长的上下文
        settings = get_settings()
        if len(context) > settings.max_context_chars:
            print(f"[WARN] 上下文过长({len(context)}字符)，按文献均分裁剪到{settings.max_context_chars}字符")
            context = self._truncate_context_per_doc(context, settings.max_context_chars)

        # 格式化提示词
        messages = prompt.format_messages(context=context, input=query)

        # 流式生成回答
        for chunk in self.llm.stream(messages):
            yield chunk.content if hasattr(chunk, 'content') else str(chunk)
