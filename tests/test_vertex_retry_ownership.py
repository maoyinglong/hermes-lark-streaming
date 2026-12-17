"""Actual proxy handler + Hermes retry policy, offline transports only."""
import importlib.util
import io
import json
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch


class VertexRetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('vertex_retry_under_test', os.environ.get('VERTEX_TEST_SOURCE', '/root/scripts/vertex_proxy_gateway.py'))
        cls.proxy = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, {'VERTEX_THOUGHT_SIGNATURE_CACHE_FILE': '/root/.hermes/cache/scratch/retry-test-no-cache.json'}):
            spec.loader.exec_module(cls.proxy)

    def response(self, headers=None):
        r = MagicMock(status_code=429, headers=headers or {})
        r.json.return_value = {'error': {'code': 429, 'status': 'RESOURCE_EXHAUSTED', 'message': 'Resource exhausted. Please try again later.'}}
        return r

    def test_8088_flash_bounded_retries_without_model_switch(self):
        for stream in [False, True]:
            with self.subTest(stream=stream):
                handler = self.proxy.ProxyHandler.__new__(self.proxy.ProxyHandler)
                body = json.dumps({'model': 'gemini-3.8-flash', 'messages': [{'role': 'user', 'content': 'offline test'}], 'stream': stream}).encode()
                handler.path = '/v1/chat/completions'
                handler.headers = {'Content-Length': str(len(body))}
                handler.rfile = io.BytesIO(body)
                handler.wfile = io.BytesIO()
                handler.send_gateway_error = MagicMock()
                response = self.response({'Retry-After': '12'})
                with patch.object(self.proxy.token_mgr, 'get_token', return_value='offline-not-a-token'), patch.object(self.proxy.requests, 'post', return_value=response) as post, patch.object(self.proxy.time, 'sleep') as sleep:
                    handler.do_POST()
                self.assertEqual(post.call_count, 3)
                for req in post.call_args_list:
                    url = req.args[0] if req.args else req.kwargs['url']
                    self.assertIn('/models/gemini-3.8-flash:', url)
                    self.assertEqual(req.kwargs['timeout'], (15, 90))
                self.assertEqual(self.proxy.get_vertex_read_timeout(60000), 300)
                sleep.assert_not_called()
                handler.send_gateway_error.assert_called_once_with(429, upstream_response=response)

    def test_8088_missing_retry_header_uses_local_policy_only_on_429(self):
        error, delay = self.proxy.upstream_error_payload(self.response(), 'request')
        self.assertEqual(delay, '65')  # local policy, not a promise of upstream recovery
        other = self.response()
        other.status_code = 503
        self.assertIsNone(self.proxy.upstream_error_payload(other, 'request')[1])
        self.assertEqual(error['type'], 'rate_limit_error')
        self.assertEqual(error['upstream']['status'], 'RESOURCE_EXHAUSTED')

    def test_real_retry_after_preserved(self):
        for value in ['12', 'Sun, 08 Nov 2026 06:00:00 GMT']:
            _, delay = self.proxy.upstream_error_payload(self.response({'Retry-After': value}), 'request')
            self.assertEqual(delay, value)

    def test_hermes_retry_policy_honors_header_without_nested_waits(self):
        from agent.turn_recovery import compute_error_backoff
        agent = MagicMock()
        error = Exception('RESOURCE_EXHAUSTED')
        error.response = NS(headers={'Retry-After': '12'})
        with patch('hermes_cli.anon_auth.on_free_model', return_value=False):
            wait = compute_error_backoff(agent, error, retry_count=1, max_retries=3, is_rate_limited=True, is_zai_coding_overload=False, base_url='http://127.0.0.1:8088/v1', model='gemini-3.8-flash')
        self.assertEqual(wait, 12)


if __name__ == '__main__':
    unittest.main()