import secrets
from typing import Optional
from fastapi import HTTPException, Header, Query
import app.config.settings as settings


# 自定义密码校验依赖函数
async def custom_verify_password(
    authorization: Optional[str] = Header(
        None, description="OpenAI 格式请求 Key, 格式: Bearer sk-xxxx"
    ),
    x_goog_api_key: Optional[str] = Header(
        None, description="Gemini 格式请求 Key, 从请求头 x-goog-api-key 获取"
    ),
    key: Optional[str] = Query(
        None, description="Gemini 格式请求 Key, 从查询参数 key 获取"
    ),
    alt: Optional[str] = None,
):
    """
    校验请求携带的访问密码或 API Key。
    """
    client_provided_api_key: Optional[str] = None

    # 提取客户端提供的 Key
    if x_goog_api_key:
        client_provided_api_key = x_goog_api_key
    elif key:
        client_provided_api_key = key
    elif authorization and authorization.startswith("Bearer "):
        token = authorization.split(" ", 1)[1]
        client_provided_api_key = token

    # 使用常量时间比对校验密码
    if (
        not isinstance(client_provided_api_key, str)
        or not client_provided_api_key
        or not secrets.compare_digest(client_provided_api_key, settings.PASSWORD)
    ):
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid token")


def verify_web_password(password: str):
    if not isinstance(password, str):
        return False
    return secrets.compare_digest(password, settings.WEB_PASSWORD)
