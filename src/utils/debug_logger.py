"""
调试日志模块
功能：提供调试日志记录功能
"""
import json
import time


class DebugLogger:
    """调试日志记录器"""
    
    def __init__(self, log_path: str = "debug-0f1450.log"):
        self.log_path = log_path
    
    def log(self, run_id: str, hypothesis_id: str, location: str, message: str, data: dict):
        """记录调试日志"""
        payload = {
            "sessionId": "0f1450",
            "runId": run_id,
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": int(time.time() * 1000),
        }
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass


# 全局调试日志实例
debug_logger = DebugLogger()