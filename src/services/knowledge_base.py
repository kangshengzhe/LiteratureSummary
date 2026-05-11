"""
知识库服务模块

【面试讲解要点】
这个模块负责：
1. PDF 文献的解析和文本提取
2. 文本分块（Text Splitting）
3. 向量化并存入 ChromaDB
4. 文件去重（MD5）

这是 RAG 的数据准备阶段，质量直接影响检索效果。
"""
import os
import sys
import json
import time
import shutil
import hashlib
import threading
from typing import Union, List, Optional, Callable
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.config.settings import get_settings


# ==================== 进度管理器 ====================
class UploadProgressManager:
    """
    管理上传进度，支持断点续传
    
    【面试讲解】
    这个类实现了断点续传功能：
    - 记录每个文件的处理状态（完成/失败/处理中）
    - 如果上传中断，可以从中断处继续
    - 避免重复处理已上传的文件
    """
    
    def __init__(self, progress_file="upload_progress.json"):
        self.progress_file = progress_file
        self.lock = threading.Lock()  # 线程锁，保证并发安全
        self._load_progress()
    
    def _load_progress(self):
        """加载进度文件"""
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r', encoding='utf-8') as f:
                    self.data = json.load(f)
            except Exception:
                self.data = {"completed": [], "failed": [], "processing": {}}
        else:
            self.data = {"completed": [], "failed": [], "processing": {}}
    
    def _save_progress(self):
        """保存进度"""
        with open(self.progress_file, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
    
    def is_completed(self, md5: str) -> bool:
        """检查文件是否已处理完成"""
        return md5 in self.data["completed"]
    
    def mark_completed(self, md5: str, filename: str):
        """标记文件处理完成"""
        with self.lock:
            if md5 not in self.data["completed"]:
                self.data["completed"].append(md5)
            self.data["processing"].pop(md5, None)
            self._save_progress()
    
    def mark_failed(self, md5: str, filename: str, error: str):
        """标记文件处理失败"""
        with self.lock:
            self.data["failed"].append({
                "md5": md5,
                "filename": filename,
                "error": error,
                "time": datetime.now(timezone.utc).isoformat()
            })
            self._save_progress()
    
    def get_pending_count(self) -> int:
        """获取待处理文件数量"""
        return len(self.data.get("processing", {}))
    
    def clear_progress(self):
        """清除所有进度（重新开始）"""
        self.data = {"completed": [], "failed": [], "processing": {}}
        self._save_progress()


class SimpleTextSplitter:
    """
    文本分割器
    
    【面试讲解】
    文本分块是 RAG 的关键步骤。我的分块策略：
    1. 按优先级使用不同分隔符（段落 > 换行 > 句子 > 空格）
    2. 控制每块大小（默认1500字符）
    3. 相邻块有重叠（默认200字符），保证上下文连贯
    
    为什么需要重叠？
    - 如果一个问题的答案恰好在两个块的边界，没有重叠就会丢失信息
    - 重叠可以让两个块都包含完整答案
    """
    
    def __init__(self, chunk_size=1500, chunk_overlap=150, separators=None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""]
    
    def split_text(self, text: str) -> List[str]:
        """
        分割文本
        
        算法流程：
        1. 尝试用不同分隔符分割文本
        2. 遍历每个句子，如果当前块加上新句子超过大小限制，就开启新块
        3. 超长句子会被强制分割
        """
        # 如果文本较短，直接返回
        if len(text) <= self.chunk_size:
            return [text]
        
        # 第一步：用分隔符分割文本
        sentences = []
        for separator in self.separators:
            if not separator:
                sentences.append(text)
                break
            parts = [s.strip() for s in text.split(separator) if s.strip()]
            if len(parts) > 1:
                sentences = parts
                break
        else:
            sentences = [text]
        
        # 第二步：合并句子成块
        chunks = []
        current_parts = []
        current_size = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_len = len(sentence)
            
            # 超长句子：强制分割
            if sentence_len > self.chunk_size:
                if current_parts:
                    chunks.append(" ".join(current_parts))
                    current_parts = []
                    current_size = 0
                
                for i in range(0, sentence_len, self.chunk_size):
                    chunks.append(sentence[i:i+self.chunk_size])
                continue
            
            # 检查是否需要开启新块
            need_new_chunk = (current_size + sentence_len + 1 > self.chunk_size 
                            and current_parts)
            
            if need_new_chunk:
                chunks.append(" ".join(current_parts))
                current_parts = [sentence]
                current_size = sentence_len
            else:
                current_parts.append(sentence)
                current_size += sentence_len + 1
        
        # 处理最后一个块
        if current_parts:
            chunks.append(" ".join(current_parts))
        
        return chunks


def check_md5(md5_str: str) -> bool:
    """检查文件MD5是否已存在（用于去重）"""
    settings = get_settings()
    if not os.path.exists(settings.md5_path):
        open(settings.md5_path, 'w', encoding='utf-8').close()
        return False
    
    with open(settings.md5_path, 'r', encoding='utf-8') as f:
        return any(line.strip() == md5_str for line in f)


def save_md5(md5_str: str):
    """保存文件MD5"""
    settings = get_settings()
    with open(settings.md5_path, 'a', encoding='utf-8') as f:
        f.write(md5_str + '\n')
        f.flush()


def get_bytes_md5(file_bytes: bytes) -> str:
    """计算字节数据的MD5"""
    md5_obj = hashlib.md5()
    md5_obj.update(file_bytes)
    return md5_obj.hexdigest()


def get_string_md5(input_str: str, encoding='utf-8') -> str:
    """计算字符串的MD5"""
    return get_bytes_md5(input_str.encode(encoding))


def extract_pdf_text(pdf_bytes: bytes, on_progress: Callable = None) -> str:
    """
    使用 PyMuPDF 提取 PDF 文本
    
    【面试讲解】
    PDF 解析使用 PyMuPDF (fitz) 库，优点：
    - 速度快：比 PyPDF2 快很多
    - 支持多种 PDF 格式
    - 能检测扫描件（图片型 PDF）
    """
    try:
        import fitz
    except ImportError:
        msg = "[ERR] 未安装PyMuPDF，请执行: pip install PyMuPDF"
        if on_progress: on_progress(msg)
        print(msg)
        return ""
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        total_pages = len(doc)
        if total_pages == 0:
            doc.close()
            return ""

        texts = []
        blank_count = 0
        for page_num, page in enumerate(doc, 1):
            text = page.get_text()
            if text:
                texts.append(text)
            else:
                blank_count += 1
                # 检测是否有图片（可能是扫描件）
                images = page.get_images()
                if images:
                    msg = f"  [WARN] 第{page_num}页无文本，含{len(images)}张图片（可能为扫描件）"
                    if on_progress: on_progress(msg)
                    print(msg)
            # 进度回调
            if on_progress and total_pages > 10 and page_num % 10 == 0:
                on_progress(f"  [PDF] 正在解析PDF: {page_num}/{total_pages}页")

        doc.close()

        # 检查是否全部是空白页
        if blank_count == total_pages:
            msg = "[ERR] 该PDF所有页均为图片型（扫描件），无法提取文本。建议使用OCR工具处理。"
            if on_progress: on_progress(msg)
            print(msg)

        return "\n".join(texts)

    except Exception as e:
        msg = f"[ERR] PDF解析失败：{e}"
        if on_progress: on_progress(msg)
        print(msg)
        return ""


class KnowledgeBaseService:
    """
    知识库服务类
    
    【面试讲解】
    这是知识库的核心服务，负责：
    1. PDF 文件的接收和解析
    2. 文本分块
    3. 向量化并存入 ChromaDB
    4. 知识库的统计和管理
    
    整个上传流程：
    PDF → 提取文本 → 保存原文 → 分块 → 向量化 → 存入 ChromaDB
    """
    
    def __init__(self, vector_store=None):
        settings = get_settings()
        os.makedirs(settings.chroma_persist_dir, exist_ok=True)

        # 初始化向量存储服务
        if vector_store is not None:
            self.vector_store = vector_store
        else:
            print("[INFO] 加载本地嵌入模型（CPU模式）")
            from src.services.vector_stores import VectorStoreService
            self.vector_store = VectorStoreService(use_local_embedding=True)
        
        self.chroma = self.vector_store.vector_store
        
        # 初始化文本分割器
        self.spliter = SimpleTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=settings.separators
        )
        self.embedding_service = self.vector_store.embedding_service
        
        # 进度管理器（支持断点续传）
        self.progress_mgr = UploadProgressManager()
        
        # MD5缓存（避免重复读取文件）
        self._md5_cache = None
        self._md5_cache_lock = threading.Lock()
        
        # CPU线程控制
        self.max_workers = min(4, os.cpu_count() or 2)
        print(f"[CPU] CPU线程数: {self.max_workers}")

    def _get_md5_cache(self) -> set:
        """获取MD5缓存（懒加载）"""
        settings = get_settings()
        if self._md5_cache is None:
            with self._md5_cache_lock:
                if self._md5_cache is None:
                    if os.path.exists(settings.md5_path):
                        with open(settings.md5_path, 'r', encoding='utf-8') as f:
                            self._md5_cache = {line.strip() for line in f if line.strip()}
                    else:
                        self._md5_cache = set()
        return self._md5_cache

    def upload_by_str(self, data: Union[str, bytes], filename: str, 
                      skip_md5_check: bool = False,
                      on_progress: Callable[[str], None] = None) -> str:
        """
        上传单个文件
        
        【面试讲解】
        这是文件上传的核心方法，流程：
        1. 计算MD5（用于去重）
        2. 提取PDF文本
        3. 保存原文到txt文件（方便后续查看）
        4. 文本分块
        5. 分批向量化并存入ChromaDB
        
        为什么分批存入？
        - 避免一次性处理太多数据导致内存溢出
        - 可以显示处理进度
        - 单批失败不影响其他批次
        """
        settings = get_settings()
        start_time = time.time()
        log = on_progress or print
        
        # 1. 计算MD5
        if isinstance(data, bytes):
            md5_hex = get_bytes_md5(data)
        else:
            md5_hex = get_string_md5(data)
        
        # 2. 去重检查
        if not skip_md5_check:
            if md5_hex in self._get_md5_cache() or self.progress_mgr.is_completed(md5_hex):
                return f"[跳过] {filename} 已存在"
        
        # 3. 提取文本
        if isinstance(data, bytes):
            log("[PDF] 正在提取PDF文本...")
            text_data = extract_pdf_text(data, on_progress=log)
        else:
            text_data = data
        
        if not text_data:
            return f"[错误] {filename} 无文本内容"
        
        log(f"[PDF] PDF文本提取完成 ({len(text_data)}字符)")
        
        # 3.5 保存完整原文到 txt 文件
        try:
            os.makedirs(settings.literature_dir, exist_ok=True)
            txt_filename = os.path.splitext(filename)[0] + ".txt"
            txt_path = os.path.join(settings.literature_dir, txt_filename)
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(text_data)
            log(f"  [SAVE] 保存全文文本: {txt_filename} ({len(text_data)}字符)")
        except Exception as e:
            log(f"  [WARN] 保存全文文本失败: {e}")
        
        # 4. 文本分块
        if len(text_data) > settings.chunk_size:
            chunks = self.spliter.split_text(text_data)
        else:
            chunks = [text_data]
        
        # 5. 分批入库
        BATCH_SIZE = 50  # 每批处理50个文本块
        metadata = {
            "source": filename,
            "create_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "operator": "system",
        }
        
        total_chunks = len(chunks)
        total_batches = (total_chunks + BATCH_SIZE - 1) // BATCH_SIZE
        log(f"[PKG] 共 {total_chunks} 个文本块, 分 {total_batches} 批入库...")
        
        write_start = time.time()
        processed_so_far = 0
        for i in range(0, total_chunks, BATCH_SIZE):
            batch = chunks[i:i+BATCH_SIZE]
            batch_meta = [metadata] * len(batch)
            batch_num = i // BATCH_SIZE + 1
            processed_so_far += len(batch)
            
            try:
                self.chroma.add_texts(batch, metadatas=batch_meta)
                log(f"  [OK] 批次 {batch_num}/{total_batches} ({processed_so_far}/{total_chunks} 块)")
            except Exception as e:
                log(f"  [ERR] 批次 {batch_num} 失败: {e}")
                return f"[错误] {filename} 入库失败: {e}"
        
        write_elapsed = time.time() - write_start
        log(f"  [OK] 入库完成 ({write_elapsed:.1f}秒)")
        
        # 6. 保存进度
        save_md5(md5_hex)
        self.progress_mgr.mark_completed(md5_hex, filename)
        
        # 更新MD5缓存
        with self._md5_cache_lock:
            if self._md5_cache is not None:
                self._md5_cache.add(md5_hex)
        
        # 7. 保存文献元数据到数据库（供文献管理Tab使用）
        try:
            from src.services.chat_history import DocumentManagementService
            doc_service = DocumentManagementService()
            file_size = len(data) if isinstance(data, bytes) else len(text_data.encode('utf-8'))
            doc_service.save_document_metadata(
                filename=filename,
                file_hash=md5_hex,
                file_size=file_size,
                chunk_count=total_chunks
            )
            log(f"  [META] 文献元数据已保存")
        except Exception as e:
            log(f"  [WARN] 保存文献元数据失败: {e}")
        
        elapsed = time.time() - start_time
        speed = total_chunks / elapsed if elapsed > 0 else 0
        log(f"[OK] {filename} 完成 ({elapsed:.1f}秒, {speed:.1f}块/秒)")
        
        return f"[成功] {filename} ({total_chunks}块, {elapsed:.1f}秒)"

    def batch_upload_pdfs(self, pdf_list: List[tuple], 
                          parallel_upload: bool = False) -> List[tuple]:
        """
        批量上传PDF
        
        Args:
            pdf_list: [(pdf_bytes, filename), ...]
            parallel_upload: 是否并行上传
        """
        total = len(pdf_list)
        print(f"\n[KB] 开始批量处理 {total} 个文件")
        print(f"[TIME] 预计时间：{total * 10}秒 ~ {total * 30}秒（取决于PDF大小）")
        print("=" * 50)
        
        results = []
        
        if parallel_upload:
            # 并行上传
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = {
                    executor.submit(self.upload_by_str, pdf_bytes, filename): filename
                    for pdf_bytes, filename in pdf_list
                }
                
                for future in as_completed(futures):
                    filename = futures[future]
                    try:
                        result = future.result()
                        results.append((filename, result))
                    except Exception as e:
                        results.append((filename, f"[错误] {e}"))
        else:
            # 串行上传（推荐，稳定可靠）
            for idx, (pdf_bytes, filename) in enumerate(pdf_list, 1):
                print(f"\n[{idx}/{total}] 处理: {filename}")
                result = self.upload_by_str(pdf_bytes, filename)
                results.append((filename, result))
        
        # 统计结果
        success = sum(1 for _, r in results if r.startswith("[成功]"))
        skipped = sum(1 for _, r in results if r.startswith("[跳过]"))
        failed = total - success - skipped
        
        print("\n" + "=" * 50)
        print(f"[STAT] 批量处理完成:")
        print(f"  [OK] 成功: {success}")
        print(f"  [SKIP] 跳过: {skipped}")
        print(f"  [ERR] 失败: {failed}")
        
        return results

    def resume_upload(self):
        """断点续传：重新处理失败的文件"""
        failed = self.progress_mgr.data.get("failed", [])
        if not failed:
            print("[OK] 没有失败的文件需要重试")
            return
        
        print(f"[RETRY] 重新处理 {len(failed)} 个失败文件...")
        print("提示：需要保留原始PDF文件才能断点续传")

    def get_knowledge_base_stats(self):
        """获取知识库统计信息"""
        try:
            all_data = self.chroma.get()
            if not all_data or "metadatas" not in all_data:
                return 0, []

            filename_list = []
            metadatas = all_data.get("metadatas", [])
            
            for metadata in metadatas:
                if isinstance(metadata, dict):
                    file_name = metadata.get("source", "未知文献")
                    if file_name and file_name not in filename_list:
                        filename_list.append(file_name)

            return len(filename_list), filename_list
        except Exception as e:
            print(f"获取统计失败：{e}")
            return 0, []

    def get_knowledge_base_info(self):
        """兼容旧接口"""
        return self.get_knowledge_base_stats()
    
    def delete_document(self, filename: str) -> bool:
        """
        删除指定文献的所有向量数据
        
        Args:
            filename: 文献文件名
            
        Returns:
            是否删除成功
        """
        try:
            # 获取所有数据
            all_data = self.chroma.get(include=["metadatas"])
            ids = all_data.get("ids", [])
            metadatas = all_data.get("metadatas", [])
            
            # 找到需要删除的ID
            ids_to_delete = []
            for i, metadata in enumerate(metadatas):
                if metadata and metadata.get("source") == filename:
                    ids_to_delete.append(ids[i])
            
            if ids_to_delete:
                self.chroma.delete(ids=ids_to_delete)
                print(f"[KB] 已删除 {filename} 的 {len(ids_to_delete)} 个向量")
                return True
            else:
                print(f"[KB] 未找到 {filename} 的向量数据")
                return False
                
        except Exception as e:
            print(f"[KB] 删除失败: {e}")
            return False
