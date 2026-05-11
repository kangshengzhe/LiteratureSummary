"""
文献摘要提取模块
从完整原文中提取最核心的摘要信息
"""
import os
import re
from typing import Dict, Optional
from src.config.settings import get_settings


class LiteratureSummarizer:
    """从完整原文中提取最核心的摘要信息"""

    MAX_SUMMARY_CHARS = 2000

    def __init__(self, literature_dir: str = None):
        settings = get_settings()
        self.literature_dir = literature_dir or settings.literature_dir

    def _load_full_text(self, filename: str) -> Optional[str]:
        """加载文献全文"""
        txt_filename = os.path.splitext(filename)[0] + ".txt"
        txt_path = os.path.join(self.literature_dir, txt_filename)
        if not os.path.exists(txt_path):
            return None
        with open(txt_path, 'r', encoding='utf-8') as f:
            return f.read()

    def _find_abstract_intro_conclusion(self, text: str):
        """定位摘要、引言、结论区域的行号范围"""
        lines = text.split('\n')
        total = len(lines)

        pattern = re.compile(
            r'^(#{1,3}\s+|\d+\.?\s*)?'
            r'(abstract|introduction|conclusion|summary|concluding|discussion|results?)'
            r'\s*[\:\n]',
            re.IGNORECASE
        )

        sections = {"abstract": None, "introduction": None, "conclusion": None}
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            m = pattern.match(stripped)
            if m:
                label = m.group(2).lower()
                if label == "abstract" and sections["abstract"] is None:
                    sections["abstract"] = i
                elif label in ("introduction",) and sections["introduction"] is None:
                    sections["introduction"] = i
                elif label in ("conclusion", "summary", "concluding") and sections["conclusion"] is None:
                    sections["conclusion"] = i

        return sections, lines, total

    def _extract_core(self, text: str) -> str:
        """提取核心内容"""
        if len(text) <= self.MAX_SUMMARY_CHARS:
            return text

        sections, lines, total_lines = self._find_abstract_intro_conclusion(text)

        selected = []

        # 取前20%
        head_end = int(total_lines * 0.20)
        selected.append((0, head_end))

        # 取摘要、引言、结论各50行
        for key, start_line in sections.items():
            if start_line is not None:
                end_line = min(start_line + 50, total_lines)
                selected.append((start_line, end_line))

        # 取后10%
        tail_start = total_lines - int(total_lines * 0.10)
        selected.append((tail_start, total_lines))

        # 合并重叠区域
        selected.sort(key=lambda x: x[0])
        merged = []
        for s, e in selected:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        # 提取文本
        result_parts = []
        for s, e in merged:
            chunk = "\n".join(lines[s:e]).strip()
            if chunk:
                result_parts.append(chunk)

        result = "\n\n".join(result_parts)

        # 截断到最大长度
        if len(result) > self.MAX_SUMMARY_CHARS:
            result = result[:self.MAX_SUMMARY_CHARS] + "\n...[truncated]"

        return result

    def summarize(self, filename: str) -> Optional[str]:
        """生成单篇文献摘要"""
        text = self._load_full_text(filename)
        if text is None:
            return None
        return self._extract_core(text)

    def summarize_all(self, filenames: list) -> Dict[str, str]:
        """批量生成文献摘要"""
        results = {}
        for fname in filenames:
            summary = self.summarize(fname)
            if summary:
                results[fname] = summary
        return results
