import asyncio
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import HTTPException
from fastapi.testclient import TestClient

import app.config.settings as settings
from app.api import routes as api_routes
from app.api.nonstream_handlers import process_request
from app.api.stream_handlers import stream_response_generator
from app.config.safety import SAFETY_SETTINGS, SAFETY_SETTINGS_G2
from app.main import app
from app.models.schemas import ChatCompletionRequest
from app.services.OpenAI import OpenAIClient
from app.services.gemini import GeminiClient, GeminiResponseWrapper
from app.utils.api_key import APIKeyManager, select_available_keys
from app.utils.auth import custom_verify_password, verify_web_password
from app.utils.cache import ResponseCacheManager
from app.utils.rate_limiting import protect_from_abuse, rate_limit_data
from app.utils.request import ActiveRequestsManager
from app.utils.stats import api_stats_manager
from app.vertex.auth import get_api_key, validate_api_key


class TestRequestManager(unittest.IsolatedAsyncioTestCase):
    async def test_clean_completed_does_not_raise_on_mutation(self):
        mgr = ActiveRequestsManager(requests_pool={})

        async def quick():
            return "ok"

        async def slow():
            await asyncio.sleep(10)

        t1 = asyncio.create_task(quick())
        t2 = asyncio.create_task(quick())
        t3 = asyncio.create_task(slow())
        await asyncio.gather(t1, t2)

        mgr.add("k1", t1)
        mgr.add("k2", t2)
        mgr.add("k3", t3)

        mgr.clean_completed()
        self.assertNotIn("k1", mgr.active_requests)
        self.assertNotIn("k2", mgr.active_requests)
        self.assertIn("k3", mgr.active_requests)
        t3.cancel()
        await asyncio.gather(t3, return_exceptions=True)


class TestAuthAndRateLimiting(unittest.IsolatedAsyncioTestCase):
    async def test_vertex_auth_validates_against_password(self):
        original = settings.PASSWORD
        try:
            settings.PASSWORD = "secret-pw"
            self.assertFalse(validate_api_key("wrong"))
            self.assertFalse(validate_api_key(""))
            self.assertTrue(validate_api_key("secret-pw"))

            with self.assertRaises(HTTPException) as ctx:
                await get_api_key("Bearer wrong")
            self.assertEqual(ctx.exception.status_code, 401)

            token = await get_api_key("Bearer secret-pw")
            self.assertEqual(token, "secret-pw")
        finally:
            settings.PASSWORD = original

    async def test_custom_and_web_password(self):
        original_pw = settings.PASSWORD
        original_web = settings.WEB_PASSWORD
        try:
            settings.PASSWORD = "pw1"
            settings.WEB_PASSWORD = "pw2"
            await custom_verify_password(
                authorization="Bearer pw1", x_goog_api_key=None, key=None
            )
            with self.assertRaises(HTTPException):
                await custom_verify_password(
                    authorization="Bearer wrong", x_goog_api_key=None, key=None
                )
            self.assertTrue(verify_web_password("pw2"))
            self.assertFalse(verify_web_password("pw1"))
        finally:
            settings.PASSWORD = original_pw
            settings.WEB_PASSWORD = original_web

    async def test_rate_limiting_uses_forwarded_ip_and_evicts_stale(self):
        rate_limit_data.clear()
        rate_limit_data["d:stale:1"] = (1, 1)

        req_a = SimpleNamespace(
            url=SimpleNamespace(path="/v1/chat/completions"),
            headers={"x-forwarded-for": "1.2.3.4, 10.0.0.1"},
            client=None,
        )
        req_b = SimpleNamespace(
            url=SimpleNamespace(path="/v1/chat/completions"),
            headers={"x-forwarded-for": "5.6.7.8"},
            client=None,
        )

        # User A hits minute limit of 1, User B should NOT be blocked
        await protect_from_abuse(req_a, max_requests_per_minute=1, max_requests_per_day_per_ip=10)
        await protect_from_abuse(req_b, max_requests_per_minute=1, max_requests_per_day_per_ip=10)

        with self.assertRaises(HTTPException) as ctx:
            await protect_from_abuse(req_a, max_requests_per_minute=1, max_requests_per_day_per_ip=10)
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertNotIn("d:stale:1", rate_limit_data)


class TestGeminiConversionAndOpenAI(unittest.TestCase):
    def test_convert_messages_handles_missing_tool_call_id_and_invalid_role(self):
        orig_random = settings.RANDOM_STRING
        try:
            settings.RANDOM_STRING = True
            messages = [
                {"role": "tool", "content": "result"},  # missing tool_call_id
                {"role": "unknown_role", "content": "ignored"},
                {"role": "user", "content": "hello"},
            ]
            contents, sys_inst = GeminiClient.convert_messages(
                GeminiClient, messages, model="gemini-2.5-flash"
            )
            self.assertIsNone(sys_inst)
            self.assertIsInstance(contents, list)
            self.assertGreaterEqual(len(contents), 1)
        finally:
            settings.RANDOM_STRING = orig_random

    def test_openai_filter_data_by_whitelist(self):
        client = OpenAIClient("test-key")
        filtered = client.filter_data_by_whitelist(
            {"model": "gemini-2.5-flash", "extra": 123}, ["model"]
        )
        self.assertEqual(filtered, {"model": "gemini-2.5-flash"})


class TestStreamAndNonStreamHandlers(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await api_stats_manager.reset()

    async def test_daily_limit_is_not_bypassed_when_all_keys_exhausted(self):
        orig_limit = settings.API_KEY_DAILY_LIMIT
        try:
            settings.API_KEY_DAILY_LIMIT = 1
            key_mgr = APIKeyManager()
            key_mgr.api_keys = ["AIzaSyTestKey0000000000000000000000001"]
            key_mgr._reset_key_stack()

            await api_stats_manager.update_stats(
                "AIzaSyTestKey0000000000000000000000001", "gemini-2.5-flash", 10
            )
            # Wait briefly for background worker or update directly
            await asyncio.sleep(1.1)

            valid, hit_limit = await select_available_keys(
                key_mgr, 1, "non-stream", "gemini-2.5-flash"
            )
            self.assertEqual(valid, [])
            self.assertTrue(hit_limit)
        finally:
            settings.API_KEY_DAILY_LIMIT = orig_limit

    async def test_true_stream_empty_response_triggers_retry(self):
        orig_fake = settings.FAKE_STREAMING
        orig_limit = settings.API_KEY_DAILY_LIMIT
        orig_empty = settings.MAX_EMPTY_RESPONSES
        orig_retry = settings.MAX_RETRY_NUM
        orig_random = settings.RANDOM_STRING
        try:
            settings.FAKE_STREAMING = False
            settings.API_KEY_DAILY_LIMIT = 100
            settings.MAX_EMPTY_RESPONSES = 2
            settings.MAX_RETRY_NUM = 2
            settings.RANDOM_STRING = False

            key_mgr = APIKeyManager()
            key_mgr.api_keys = [
                "AIzaSyTestKey0000000000000000000000001",
                "AIzaSyTestKey0000000000000000000000002",
            ]
            key_mgr._reset_key_stack()
            cache_mgr = ResponseCacheManager(expiry_time=60, max_entries=10)

            call_count = 0

            async def fake_stream_chat(self, *args, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    # First key returns an empty candidate chunk
                    yield GeminiResponseWrapper({"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]})
                else:
                    # Second key returns actual text
                    yield GeminiResponseWrapper({"candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}]})

            req = ChatCompletionRequest(
                model="gemini-2.5-flash",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
            )

            chunks = []
            with patch.object(GeminiClient, "stream_chat", fake_stream_chat):
                async for chunk in stream_response_generator(
                    req, key_mgr, cache_mgr, SAFETY_SETTINGS, SAFETY_SETTINGS_G2, "cache1"
                ):
                    chunks.append(chunk)

            self.assertEqual(call_count, 2)
            self.assertTrue(any('"content": "hi"' in c for c in chunks))
        finally:
            settings.FAKE_STREAMING = orig_fake
            settings.API_KEY_DAILY_LIMIT = orig_limit
            settings.MAX_EMPTY_RESPONSES = orig_empty
            settings.MAX_RETRY_NUM = orig_retry
            settings.RANDOM_STRING = orig_random

    async def test_nonstream_concurrent_sibling_caches_response(self):
        orig_conc = settings.CONCURRENT_REQUESTS
        orig_retry = settings.MAX_RETRY_NUM
        orig_keepalive = settings.NONSTREAM_KEEPALIVE_ENABLED
        orig_random = settings.RANDOM_STRING
        try:
            settings.CONCURRENT_REQUESTS = 2
            settings.MAX_RETRY_NUM = 2
            settings.NONSTREAM_KEEPALIVE_ENABLED = False
            settings.RANDOM_STRING = False

            key_mgr = APIKeyManager()
            key_mgr.api_keys = [
                "AIzaSyTestKey0000000000000000000000001",
                "AIzaSyTestKey0000000000000000000000002",
            ]
            key_mgr._reset_key_stack()
            cache_mgr = ResponseCacheManager(expiry_time=60, max_entries=10)

            async def fake_complete_chat(self, *args, **kwargs):
                if self.api_key.endswith("1"):
                    return GeminiResponseWrapper(
                        {"candidates": [{"content": {"parts": [{"text": "fast"}]}, "finishReason": "STOP"}]}
                    )
                await asyncio.sleep(0.05)
                return GeminiResponseWrapper(
                    {"candidates": [{"content": {"parts": [{"text": "second"}]}, "finishReason": "STOP"}]}
                )

            req = ChatCompletionRequest(
                model="gemini-2.5-flash",
                messages=[{"role": "user", "content": "hello"}],
                stream=False,
            )

            with patch.object(GeminiClient, "complete_chat", fake_complete_chat):
                result = await process_request(
                    req, key_mgr, cache_mgr, SAFETY_SETTINGS, SAFETY_SETTINGS_G2, "cache2"
                )
                self.assertEqual(result["choices"][0]["message"]["content"], "fast")
                await asyncio.sleep(0.1)

            cached, hit = await cache_mgr.get_and_remove("cache2")
            self.assertTrue(hit)
            self.assertEqual(cached.text, "second")
        finally:
            settings.CONCURRENT_REQUESTS = orig_conc
            settings.MAX_RETRY_NUM = orig_retry
            settings.NONSTREAM_KEEPALIVE_ENABLED = orig_keepalive
            settings.RANDOM_STRING = orig_random


class TestAppIntegration(unittest.TestCase):
    def test_root_url_does_not_corrupt_https(self):
        with patch("app.main.check_version", new=AsyncMock(return_value=False)), patch(
            "app.main.init_vertex_ai", new=AsyncMock(return_value=False)
        ), patch("app.main.open_browser"):
            with TestClient(app, base_url="https://example.hf.space") as client:
                resp = client.get("/")
                self.assertEqual(resp.status_code, 200)
                self.assertNotIn("httpss://", resp.text)

    def test_vertex_routes_work_when_current_api_key_is_none(self):
        orig_pw = settings.PASSWORD
        orig_web = settings.WEB_PASSWORD
        try:
            settings.PASSWORD = "test-pw"
            settings.WEB_PASSWORD = "test-pw"
            with patch("app.main.check_version", new=AsyncMock(return_value=False)), patch(
                "app.main.init_vertex_ai", new=AsyncMock(return_value=False)
            ), patch("app.main.open_browser"), patch(
                "app.vertex.routes.models_api.list_models",
                new=AsyncMock(return_value={"object": "list", "data": []}),
            ):
                with TestClient(app) as client:
                    api_routes.current_api_key = None
                    resp = client.get(
                        "/vertex/models",
                        headers={"Authorization": "Bearer test-pw"},
                    )
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(resp.json()["data"], [])

                    # Verify update-config handles boolean true for vertex_express_api_key
                    upd = client.post(
                        "/api/update-config",
                        json={
                            "password": "test-pw",
                            "key": "vertex_express_api_key",
                            "value": True,
                        },
                    )
                    self.assertEqual(upd.status_code, 200)
        finally:
            settings.PASSWORD = orig_pw
            settings.WEB_PASSWORD = orig_web

    def test_gemini_native_models_forwards_pagination_and_error_shape(self):
        from app.utils.response import gemini_from_text

        err_obj = gemini_from_text(content="oops", finish_reason="STOP", stream=False)
        self.assertIsInstance(err_obj["candidates"], list)
        self.assertEqual(err_obj["candidates"][0]["content"]["parts"][0]["text"], "oops")
        self.assertEqual(err_obj["candidates"][0]["finishReason"], "STOP")

        err_sse = gemini_from_text(content="oops", finish_reason="STOP", stream=True)
        parsed = json.loads(err_sse.removeprefix("data: ").strip())
        self.assertIsInstance(parsed["candidates"], list)

        orig_pw = settings.PASSWORD
        try:
            settings.PASSWORD = "test-pw"
            mock_list_native = AsyncMock(return_value={"models": []})
            with patch("app.main.check_version", new=AsyncMock(return_value=False)), patch(
                "app.main.init_vertex_ai", new=AsyncMock(return_value=False)
            ), patch("app.main.open_browser"), patch.object(
                GeminiClient, "list_native_models", mock_list_native
            ):
                with TestClient(app) as client:
                    api_routes.key_manager.api_keys = ["AIzaSyTestKey0000000000000000000000001"]
                    api_routes.key_manager._reset_key_stack()
                    resp = client.get(
                        "/gemini/v1beta/models?pageToken=tok123&pageSize=50",
                        headers={"x-goog-api-key": "test-pw"},
                    )
                    self.assertEqual(resp.status_code, 200)
                    mock_list_native.assert_awaited_once()
                    _, kwargs = mock_list_native.call_args
                    self.assertEqual(kwargs["page_token"], "tok123")
                    self.assertEqual(kwargs["page_size"], 50)
        finally:
            settings.PASSWORD = orig_pw


if __name__ == "__main__":
    unittest.main()
