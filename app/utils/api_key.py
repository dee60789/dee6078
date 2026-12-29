import random
import re
import os
import logging
import asyncio
from apscheduler.schedulers.background import BackgroundScheduler
from app.utils.logging import format_log_message
import app.config.settings as settings

logger = logging.getLogger("my_logger")


class APIKeyManager:
    def __init__(self):
        # 同時支援舊 AIzaSy 同新 AQ. Auth Key
        self.api_keys = re.findall(r"(?:AIzaSy[a-zA-Z0-9_-]{33}|AQ\.[a-zA-Z0-9_-]+)", settings.GEMINI_API_KEYS)
        # 加载更多 GEMINI_API_KEYS
        for i in range(1, 99):
            if keys := os.environ.get(f"GEMINI_API_KEYS_{i}", ""):
                self.api_keys += re.findall(r"(?:AIzaSy[a-zA-Z0-9_-]{33}|AQ\.[a-zA-Z0-9_-]+)", keys)
            else:
                break

        self.key_stack = []  # 初始化密钥栈
        self._reset_key_stack()  # 初始化时创建随机密钥栈
        self.scheduler = BackgroundScheduler()
        self.scheduler.start()
        self.lock = asyncio.Lock()  # Added lock

    def _reset_key_stack(self):
        """创建并随机化密钥栈"""
        shuffled_keys = self.api_keys[:]  # 创建 api_keys 的副本以避免直接修改原列表
        random.shuffle(shuffled_keys)
        self.key_stack = shuffled_keys

    async def get_available_key(self):
        """从栈顶获取密钥，若栈空则重新生成

        实现负载均衡：
        1. 维护一个随机排序的栈存储apikey
        2. 每次调用从栈顶取出一个key返回
        3. 栈空时重新随机生成栈
        4. 确保异步和并发安全
        """
        async with self.lock:
            # 如果栈为空，重新生成
            if not self.key_stack:
                self._reset_key_stack()

            # 从栈顶取出key
            if self.key_stack:
                return self.key_stack.pop()

            # 如果没有可用的API密钥，记录错误
            if not self.api_keys:
                log_msg = format_log_message("ERROR", "没有配置任何 API 密钥！")
                logger.error(log_msg)
            log_msg = format_log_message("ERROR", "没有可用的API密钥！")
            logger.error(log_msg)
            return None

    def show_all_keys(self):
        log_msg = format_log_message(
            "INFO", f"当前可用API key个数: {len(self.api_keys)} "
        )
        logger.info(log_msg)
        for i, api_key in enumerate(self.api_keys):
            log_msg = format_log_message(
                "INFO", f"API Key{i}: {api_key[:8]}...{api_key[-3:]}"
            )
            logger.info(log_msg)

    # def blacklist_key(self, key):
    #     log_msg = format_log_message('WARNING', f"{key[:8]} → 暂时禁用 {self.api_key_blacklist_duration} 秒")
    #     logger.warning(log_msg)
    #     self.api_key_blacklist.add(key)
    #     self.scheduler.add_job(lambda: self.api_key_blacklist.discard(key), 'date',
    #                            run_date=datetime.now() + timedelta(seconds=self.api_key_blacklist_duration))


async def select_available_keys(
    key_manager,
    batch_size: int,
    request_type: str,
    model: str,
):
    """按批获取未达到每日上限的可用 API 密钥，返回 (valid_keys, hit_daily_limit)。"""
    from app.utils.logging import log
    from app.utils.stats import get_api_key_usage

    valid_keys = []
    checked_keys = set()
    all_keys_checked = False

    while len(valid_keys) < batch_size:
        api_key = await key_manager.get_available_key()
        if not api_key:
            break

        if api_key in checked_keys:
            all_keys_checked = True
            break

        checked_keys.add(api_key)
        usage = await get_api_key_usage(settings.api_call_stats, api_key)
        if settings.API_KEY_DAILY_LIMIT <= 0 or usage < settings.API_KEY_DAILY_LIMIT:
            valid_keys.append(api_key)
        else:
            log(
                "warning",
                f"API密钥 {api_key[:8]}... 已达到每日调用限制 ({usage}/{settings.API_KEY_DAILY_LIMIT})",
                extra={
                    "key": api_key[:8],
                    "request_type": request_type,
                    "model": model,
                },
            )

    hit_daily_limit = bool(all_keys_checked and not valid_keys)
    if hit_daily_limit:
        log(
            "warning",
            "所有API密钥已达到每日调用限制，停止继续轮询",
            extra={"request_type": request_type, "model": model},
        )

    return valid_keys, hit_daily_limit


def attach_exception_consumer(tasks):
    """为后台继续运行的并发缓存任务挂载异常消费回调，避免未检索异常警告。"""
    def _consume(task: asyncio.Task):
        if not task.cancelled():
            task.exception()

    for _, task in tasks:
        if not task.done():
            task.add_done_callback(_consume)


async def cancel_pending_tasks(tasks):
    """取消尚未完成的并发任务并回收其异常，避免未消费异常警告。"""
    pending = [task for _, task in tasks if not task.done()]
    if not pending:
        return
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


async def test_api_key(api_key: str) -> bool:
    """
    测试 API 密钥是否有效。
    """
    try:
        from app.services.gemini import GeminiClient

        url = "https://generativelanguage.googleapis.com/v1beta/models?key={}".format(
            api_key
        )
        client = GeminiClient.get_async_client()
        response = await client.get(url, timeout=15)
        response.raise_for_status()
        return True
    except Exception:
        return False
