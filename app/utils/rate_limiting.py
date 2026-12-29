import time
import asyncio
from fastapi import HTTPException, Request

rate_limit_data = {}
rate_limit_lock = asyncio.Lock()
_last_cleanup_time = 0


def get_client_ip(request: Request) -> str:
    """提取客户端真实 IP，兼容反向代理（如 Hugging Face Spaces）。"""
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        first_ip = forwarded_for.split(",")[0].strip()
        if first_ip:
            return first_ip
    real_ip = request.headers.get("x-real-ip")
    if real_ip and real_ip.strip():
        return real_ip.strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _cleanup_expired_entries(now: int):
    """清理过期的速率限制键，防止内存无限增长。"""
    global _last_cleanup_time
    if now - _last_cleanup_time < 60 and len(rate_limit_data) < 2000:
        return
    _last_cleanup_time = now
    expired_keys = [
        k
        for k, (_, ts) in rate_limit_data.items()
        if now - ts >= 86400
    ]
    for k in expired_keys:
        rate_limit_data.pop(k, None)


async def protect_from_abuse(
    request: Request,
    max_requests_per_minute: int = 30,
    max_requests_per_day_per_ip: int = 600,
):
    now = int(time.time())
    minute = now // 60
    day = now // (60 * 60 * 24)
    client_ip = get_client_ip(request)

    minute_key = f"m:{client_ip}:{request.url.path}:{minute}"
    day_key = f"d:{client_ip}:{day}"

    async with rate_limit_lock:
        _cleanup_expired_entries(now)

        minute_count, minute_timestamp = rate_limit_data.get(minute_key, (0, now))
        if now - minute_timestamp >= 60:
            minute_count = 0
            minute_timestamp = now
        minute_count += 1
        rate_limit_data[minute_key] = (minute_count, minute_timestamp)

        day_count, day_timestamp = rate_limit_data.get(day_key, (0, now))
        if now - day_timestamp >= 86400:
            day_count = 0
            day_timestamp = now
        day_count += 1
        rate_limit_data[day_key] = (day_count, day_timestamp)

    if minute_count > max_requests_per_minute:
        raise HTTPException(
            status_code=429,
            detail={
                "message": "Too many requests per minute",
                "limit": max_requests_per_minute,
            },
        )
    if day_count > max_requests_per_day_per_ip:
        raise HTTPException(
            status_code=429,
            detail={
                "message": "Too many requests per day from this IP",
                "limit": max_requests_per_day_per_ip,
            },
        )
