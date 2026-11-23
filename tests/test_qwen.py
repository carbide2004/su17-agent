import base64
import io
import json
import socket
import threading
import unittest
from unittest.mock import patch

from su17_agent.qwen import QwenClient, QwenError


TOOLS = [{"type": "function", "function": {
    "name": "observe", "description": "Capture a view",
    "parameters": {"type": "object", "properties": {"after_action_id": {"type": "string"}}},
}}]
CONTEXT = {"task": "拍一张前视图", "budget": {"observations_left": 1}}


def completion(arguments='{"after_action_id":"a1"}', *, name="observe"):
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"type": "function", "id": "call_1", "function": {
            "name": name, "arguments": arguments,
        }}],
    }}]}


def http_response(body, *, status=b"200 OK", headers=None):
    if headers is None:
        headers = b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
    return b"HTTP/1.1 " + status + b"\r\n" + headers + b"\r\n" + body


class WireSocket:
    """Keep HTTPConnection's real request and response handling without opening a socket."""

    def __init__(self, response):
        self.reader = io.BytesIO(response) if isinstance(response, bytes) else response
        self.sent = bytearray()
        self.timeout = None
        self.closed = False
        self.stopped = threading.Event()

    def setsockopt(self, *args):
        pass

    def settimeout(self, timeout):
        self.timeout = timeout

    def sendall(self, data):
        self.sent.extend(data)

    def makefile(self, mode):
        if mode != "rb":
            raise AssertionError(mode)
        return self.reader

    def shutdown(self, how):
        if how != socket.SHUT_RDWR:
            raise AssertionError(how)
        self.stopped.set()

    def close(self):
        self.closed = True

    def request(self):
        head, body = self.sent.split(b"\r\n\r\n", 1)
        first, *lines = head.decode("ascii").split("\r\n")
        headers = {name.lower(): value for name, _, value in (line.partition(": ") for line in lines)}
        return first, headers, json.loads(body)


class StalledReader(io.BytesIO):
    def read1(self, size=-1):
        if not self.socket.stopped.wait(2):
            raise AssertionError("HTTP deadline did not shut down the socket")
        return b""


class QwenClientTests(unittest.TestCase):
    def setUp(self):
        self.client = QwenClient("http://localhost:8000/v1", "local-qwen")
        self.valid_body = json.dumps(completion()).encode("utf-8")
        patcher = patch("socket.create_connection", side_effect=AssertionError("unexpected connection"))
        self.connect = patcher.start()
        self.addCleanup(patcher.stop)

    def wire(self, response):
        self.connect.reset_mock()
        self.socket = WireSocket(response)
        self.connect.side_effect = None
        self.connect.return_value = self.socket
        return self.socket

    def decide(self, *, client=None, context=CONTEXT, tools=TOOLS, image=None, timeout=2):
        return (client or self.client).decide(context, tools=tools, image=image, timeout=timeout)

    def test_text_request_and_response(self):
        sock = self.wire(http_response(self.valid_body))
        self.assertEqual(self.decide(), {"name": "observe", "arguments": {"after_action_id": "a1"}})
        ((host, port), timeout, _), _ = self.connect.call_args
        self.assertEqual((host, port), ("127.0.0.1", 8000))
        self.assertGreater(timeout, 0)
        self.assertLessEqual(timeout, 2)
        self.assertGreater(sock.timeout, 0)
        self.assertLessEqual(sock.timeout, timeout)
        self.assertTrue(sock.closed)
        first, headers, payload = sock.request()
        self.assertEqual(first, "POST /v1/chat/completions HTTP/1.1")
        self.assertEqual(headers["content-type"], "application/json")
        self.assertNotIn("authorization", headers)
        self.assertEqual(payload["model"], "local-qwen")
        self.assertEqual(payload["tools"], TOOLS)
        self.assertEqual(payload["tool_choice"], "required")
        self.assertIs(payload["parallel_tool_calls"], False)
        self.assertIs(payload["stream"], False)
        self.assertEqual(payload["n"], 1)
        self.assertNotIn("chat_template_kwargs", payload)
        system, user = payload["messages"]
        self.assertEqual(system["role"], "system")
        self.assertTrue(system["content"])
        self.assertEqual(user["role"], "user")
        self.assertEqual(json.loads(user["content"]), CONTEXT)

    def test_constrained_json_uses_one_branch_per_tool(self):
        from su17_agent.tools import schemas

        tools = schemas({'observe', 'look'}, settled_actions=())
        call = {'name': 'observe', 'arguments': {}}
        wire_body = {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(call)}}]}
        sock = self.wire(http_response(json.dumps(wire_body).encode()))
        client = QwenClient('http://localhost:8000', 'local-qwen', constrained_json=True)
        self.assertEqual(self.decide(client=client, tools=tools), call)
        payload = sock.request()[2]
        self.assertNotIn('tool_choice', payload)
        branches = payload['structured_outputs']['json']['anyOf']
        self.assertEqual({x['properties']['name']['enum'][0] for x in branches}, {'observe', 'look'})
        branch = next(x for x in branches if x['properties']['name']['enum'] == ['observe'])
        self.assertIs(branch['properties']['arguments']['additionalProperties'], False)
        self.assertEqual(branch['properties']['arguments']['properties'], {})

    def test_disable_thinking_is_opt_in(self):
        client = QwenClient("http://localhost:8000", "local-qwen", enable_thinking=False)
        sock = self.wire(http_response(self.valid_body))
        self.decide(client=client)
        self.assertEqual(sock.request()[2]["chat_template_kwargs"], {"enable_thinking": False})

    def test_one_image_and_explicit_bearer_token(self):
        client = QwenClient("http://[::1]:8080/v1/chat/completions", "local-qwen", api_key="fixture-key")
        for mime, image in (("jpeg", b"\xff\xd8\xff\xe0\xff\xd9"),
                            ("png", b"\x89PNG\r\n\x1a\nfixture")):
            with self.subTest(mime=mime):
                sock = self.wire(http_response(self.valid_body))
                self.decide(client=client, image=image)
                self.assertEqual(self.connect.call_args.args[0], ("::1", 8080))
                _, headers, payload = sock.request()
                self.assertEqual(headers["authorization"], "Bearer fixture-key")
                user = payload["messages"][-1]
                self.assertEqual(user["role"], "user")
                text, image_part = user["content"]
                self.assertEqual(text["type"], "text")
                self.assertEqual(json.loads(text["text"]), CONTEXT)
                self.assertEqual(image_part, {"type": "image_url", "image_url": {
                    "url": f"data:image/{mime};base64,{base64.b64encode(image).decode('ascii')}",
                }})

    def test_only_loopback_endpoints(self):
        for endpoint in (
            "http://example.org/v1", "http://0.0.0.0:8000", "http://[::]:8000",
            "http://169.254.169.254", "http://localhost.example.org", "//localhost",
            "http://localhost@127.0.0.1", "http://127.0.0.1@evil.example",
            "http://[::1]evil.example", "http://127.0.0.1:0", "http://127.0.0.1:65536",
            "http://localhost/v1?", "http://localhost/v1#", "http://localhost/other",
            "http://local\nhost", "https://localhost:8000", "http://127.1",
        ):
            with self.subTest(endpoint=endpoint), self.assertRaises(QwenError):
                QwenClient(endpoint, "local-qwen")
        self.connect.assert_not_called()

    def test_environment_does_not_supply_auth_or_proxy(self):
        sock = self.wire(http_response(self.valid_body))
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-key", "QWEN_API_KEY": "fixture-key",
                                       "HTTP_PROXY": "http://proxy.invalid:1234", "NO_PROXY": ""}):
            self.decide(client=QwenClient("http://127.0.0.2:8000", "local-qwen"))
        self.assertNotIn("authorization", sock.request()[1])
        self.assertEqual(self.connect.call_args.args[0], ("127.0.0.2", 8000))

    def test_http_errors_do_not_follow_redirects_or_expose_body_or_auth(self):
        client = QwenClient("http://localhost", "local-qwen", api_key="fixture-key")
        body = b"Bearer fixture-key; private prompt"
        for status, headers in ((302, b"Location: http://example.org/\r\n"), (401, b"")):
            with self.subTest(status=status):
                sock = self.wire(http_response(body, status=f"{status} Error".encode(), headers=headers))
                with self.assertRaises(QwenError) as caught:
                    self.decide(client=client)
                self.assertEqual(str(caught.exception), f"Qwen endpoint returned HTTP {status}")
                self.connect.assert_called_once()
                self.assertTrue(sock.closed)

    def test_malformed_completions(self):
        call = completion()["choices"][0]["message"]["tool_calls"][0]
        cases = (
            {"choices": []}, {"choices": [None]}, {"choices": completion()["choices"] * 2},
            {"choices": [{"message": {"content": "Please observe"}}]},
            {"choices": [{"message": {"tool_calls": [call, call]}}]},
            {"choices": [{"message": {"tool_calls": [{**call, "type": "bad"}]}}]},
            {"choices": [{"message": {"role": "user", "tool_calls": [call]}}]},
            {"choices": [{"finish_reason": "length", "message": {"tool_calls": [call]}}]},
            {"choices": [{"message": {"function_call": call["function"], "tool_calls": [call]}}]},
            completion(name="finish"), completion(name=[]), completion(arguments={}),
            completion(arguments="[]"), completion(arguments="null"), completion(arguments="{broken"),
            completion(arguments='{"x":NaN}'), completion(arguments='{"x":1e1000}'),
            completion(arguments='{"x":1,"x":2}'), completion(arguments="{} trailing"),
            {**completion(), "error": {"message": "sensitive response"}},
        )
        bodies = [json.dumps(case).encode("utf-8") for case in cases] + [
            b"not json", b"\xff", b'{"choices":[],"choices":[{}]}', b"[" * 4096 + b"]" * 4096,
        ]
        for body in bodies:
            with self.subTest(body=body[:200]), self.assertRaisesRegex(QwenError, "one enabled function call"):
                self.wire(http_response(body))
                self.decide()

    def test_response_limit_with_and_without_content_length(self):
        size = len(self.valid_body)
        client = QwenClient("http://localhost", "local-qwen", max_response_bytes=size)
        for extra in (b"", b" "):
            body = self.valid_body + extra
            forms = (
                http_response(body),
                http_response(body, headers=b"Connection: close\r\n"),
                http_response(f"{len(body):X}\r\n".encode() + body + b"\r\n0\r\n\r\n",
                              headers=b"Transfer-Encoding: chunked\r\n"),
            )
            for response in forms:
                with self.subTest(response=response[:90], extra=extra):
                    self.wire(response)
                    if extra:
                        with self.assertRaisesRegex(QwenError, "exceeds the byte limit"):
                            self.decide(client=client)
                    else:
                        self.assertEqual(self.decide(client=client)["name"], "observe")

    def test_oversized_content_length_rejected_without_reading_body(self):
        client = QwenClient("http://localhost", "local-qwen", max_response_bytes=100)
        reader = StalledReader(http_response(b"", headers=b"Content-Length: 101\r\n"))
        self.wire(reader)
        with self.assertRaisesRegex(QwenError, "exceeds the byte limit"):
            self.decide(client=client)

    def test_malformed_http_framing(self):
        cases = (
            (b"Content-Length: -1\r\n", "invalid Content-Length"),
            (b"Content-Length: 3\r\nContent-Length: 3\r\n", "invalid Content-Length"),
            (b"Transfer-Encoding: identity\r\n", "invalid HTTP framing"),
            (b"Transfer-Encoding: chunked\r\nContent-Length: 3\r\n", "invalid HTTP framing"),
            (f"Content-Length: {len(self.valid_body) + 1}\r\n".encode(), "before Content-Length"),
            (b"Transfer-Encoding: chunked\r\n", "HTTP request or response failed"),
        )
        for headers, error in cases:
            with self.subTest(headers=headers), self.assertRaisesRegex(QwenError, error):
                self.wire(http_response(self.valid_body, headers=headers))
                self.decide()

    def test_total_deadline_aborts_waiting_for_a_body(self):
        reader = StalledReader(http_response(b"", headers=b"Connection: close\r\n"))
        reader.socket = self.wire(reader)
        with self.assertRaisesRegex(QwenError, "timed out"):
            self.decide(timeout=0.05)
        self.assertTrue(reader.socket.stopped.is_set())
        self.assertTrue(reader.socket.closed)

    def test_connection_error_is_sanitized(self):
        self.connect.side_effect = OSError("request with sensitive values")
        with self.assertRaisesRegex(QwenError, "^Qwen HTTP request or response failed$"):
            self.decide()

    def test_invalid_request_inputs_do_not_connect(self):
        for kwargs in ({"timeout": 0}, {"timeout": float("nan")}, {"timeout": float("inf")},
                       {"timeout": -1}, {"timeout": True}, {"timeout": "1"},
                       {"image": b"not an encoded image"}, {"image": b""},
                       {"context": []}, {"context": {"x": object()}}, {"context": {"x": float("nan")}},
                       {"tools": []}, {"tools": [{}]}, {"tools": TOOLS * 2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(QwenError):
                self.decide(**kwargs)
        self.connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
