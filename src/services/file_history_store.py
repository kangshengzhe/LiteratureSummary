import json
import os
from typing import Sequence
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict

# 线程锁：防止Streamlit多请求并发写入导致数据丢失
from threading import Lock


def get_history(session_id):
    return FileChatMessageHistory(session_id, storage_path="chat_history")


class FileChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, session_id: str, storage_path: str):
        self.session_id = session_id
        self.storage_path = storage_path
        # 优化1：添加.json后缀，文件更规范
        self.file_path = os.path.join(self.storage_path, f"{self.session_id}.json")

        # 自动创建文件夹
        os.makedirs(self.storage_path, exist_ok=True)

        # 优化2：添加缓存，减少硬盘IO
        self._messages: list[BaseMessage] | None = None
        # 优化3：添加线程锁，防止并发写入覆盖
        self.lock = Lock()

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        with self.lock:  # 加锁保护
            # 先读取缓存/文件
            all_messages = list(self.messages)
            all_messages.extend(messages)

            # 序列化并写入（带缩进，方便查看）
            new_messages = [message_to_dict(msg) for msg in all_messages]
            with open(self.file_path, "w", encoding="utf-8") as f:
                json.dump(new_messages, f, ensure_ascii=False, indent=2)

            # 更新缓存
            self._messages = all_messages

    @property
    def messages(self) -> list[BaseMessage]:
        # 缓存存在直接返回，不用重复读文件
        if self._messages is not None:
            return self._messages

        # 缓存不存在，读取文件
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                messages_data = json.load(f)
                self._messages = messages_from_dict(messages_data)
                return self._messages
        except FileNotFoundError:
            self._messages = []
            return self._messages

    def clear(self) -> None:
        with self.lock:
            # 清空文件和缓存
            with open(self.file_path, "w", encoding="utf-8") as f:
                json.dump([], f)
            self._messages = []