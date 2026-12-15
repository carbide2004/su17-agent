import base64
import io
import json
import threading
import unittest
from unittest.mock import patch

from su17_agent.qwen import MAX_IMAGES, BadReply, QwenClient, QwenError, fit
from su17_agent.tools import schemas


JPEG = b'\xff\xd8\xff\xd9'
CONTEXT = [dict(role='user', text='用户：拍一张前视图', instruction=True)]
LOOK = {'name': 'look', 'arguments': {}}


def completion(text='', call=None, *, finish_reason='stop', content=None, stop_reason='completed'):
    if content is None:
        content = json.dumps(dict(thought=text, **call) if call else
                             dict(thought='想', name='speak', arguments=dict(stop_reason=stop_reason, text=text)))
    return json.dumps({'choices': [{'finish_reason': finish_reason, 'message': {'content': content}}]}).encode()


def http_response(body, *, status='200 OK', extra_headers=''):
    return f'HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\n{extra_headers}\r\n'.encode() + body


class WireSocket:
    """Use the real HTTP client without opening a socket."""

    def __init__(self, response):
        self.reader = io.BytesIO(response) if isinstance(response, bytes) else response
        self.sent = bytearray()
        self.stopped = threading.Event()
        self.closed = False

    def setsockopt(self, *args):
        pass

    def settimeout(self, timeout):
        pass

    def sendall(self, data):
        self.sent.extend(data)

    def makefile(self, mode):
        return self.reader

    def shutdown(self, how):
        self.stopped.set()

    def close(self):
        self.closed = True

    def request(self):
        head, body = self.sent.split(b'\r\n\r\n', 1)
        first, *lines = head.decode('ascii').split('\r\n')
        headers = dict(line.lower().split(': ', 1) for line in lines)
        return first, headers, json.loads(body)


class StalledReader(io.BytesIO):
    def read1(self, size=-1):
        if not self.stopped.wait(2):
            raise AssertionError('Qwen deadline did not shut down the socket')
        return b''

    read = read1


class QwenClientTests(unittest.TestCase):
    def setUp(self):
        self.tools = schemas({'look'})
        self.client = QwenClient('http://localhost:8000/v1', 'local-qwen')
        self.connect = self.enter_patch('socket.create_connection')
        self.connect.side_effect = AssertionError('unexpected socket connection')

    def enter_patch(self, target):
        patcher = patch(target)
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def wire(self, response):
        self.connect.reset_mock(side_effect=True)
        self.connect.return_value = sock = WireSocket(response)
        return sock

    def decide(self, *, client=None, context=CONTEXT, timeout=2):
        return (client or self.client).decide(context, tools=self.tools, timeout=timeout)

    def test_sends_tool_results_with_several_images(self):
        context = [*CONTEXT]
        for i in (1, 2):
            context += [dict(role='assistant', text='想', call=dict(LOOK, id=f'c{i}')),
                        dict(role='tool', call_id=f'c{i}', text='结果', image=JPEG, frame_id=f'f{i}')]
        sock = self.wire(http_response(completion('先看。', LOOK)))
        self.assertEqual(self.decide(context=context), dict(text='先看。', call=LOOK))
        first, _, request = sock.request()
        self.assertEqual(first, 'POST /v1/chat/completions HTTP/1.1')
        self.assertEqual([m['role'] for m in request['messages']],
                         ['system', 'user', 'assistant', 'user', 'assistant', 'user'])
        self.assertEqual(json.loads(request['messages'][2]['content']), dict(LOOK, thought='想'))
        self.assertIn('f2', request['messages'][-1]['content'][0]['text'])
        self.assertEqual(request['messages'][3]['content'][1], {'type': 'image_url', 'image_url': {
            'url': 'data:image/jpeg;base64,' + base64.b64encode(JPEG).decode('ascii')}})
        branches = request['structured_outputs']['json']['anyOf']
        self.assertEqual({b['properties']['name']['enum'][0] for b in branches}, {'look', 'speak'})

    def test_speak_is_speech(self):
        text = '你说的「第二层」是从哪边数？'
        sock = self.wire(http_response(completion(text, stop_reason='need_user_choice')))
        self.assertEqual(self.decide(), dict(text=text, call=None, stop_reason='need_user_choice'))
        _, _, request = sock.request()
        speak_branch = next(b for b in request['structured_outputs']['json']['anyOf']
                            if b['properties']['name']['enum'] == ['speak'])
        self.assertEqual(speak_branch['properties']['arguments']['properties']['stop_reason']['enum'],
                         ['completed', 'need_user_choice', 'blocked_or_limit'])

    def test_rejects_truncated_or_malformed_actions(self):
        for body in (completion('半句', finish_reason='length'), completion(content=''), completion(content='[]'),
                     completion(content='{"name": "look", "arguments": {}}'),
                     completion(content='{"thought": "想", "name": "speak", "arguments": {"text": "缺理由"}}'),
                     completion(content='{"thought": "想", "name": "speak", "arguments": {"stop_reason": "progress", "text": "错理由"}}')):
            with self.subTest(body=body), self.assertRaises(BadReply):
                self.wire(http_response(body))
                self.decide()

    def test_fit_preserves_pending_choice_when_previous_evidence_is_pruned(self):
        messages = [dict(role='user', text='量哪辆叉车\n[状态] stale', instruction=True),
                    dict(role='assistant', text='inspect', call=LOOK),
                    dict(role='tool', text='x' * 9000),
                    dict(role='assistant', text='黄色还是红色？', stop_reason='need_user_choice'),
                    dict(role='user', text='黄色那辆', instruction=True)]
        kept = fit(messages, 8192)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]['text'], '量哪辆叉车\n[上轮追问] 黄色还是红色？\n[用户回复] 黄色那辆')
        self.assertEqual(messages[-1]['text'], '黄色那辆')

    def test_fit_drops_oldest_images_then_steps_but_keeps_the_request(self):
        messages = [dict(role='user', text='旧' * 900, instruction=True), dict(role='assistant', text='说完'),
                    dict(role='user', text='现在的任务', instruction=True)]
        for i in range(8):
            messages += [dict(role='assistant', text='想', call=dict(LOOK, id=f'c{i}')),
                         dict(role='tool', call_id=f'c{i}', text='x' * 300, image=JPEG, frame_id=f'f{i}')]
        kept = fit(messages, 100_000)
        self.assertEqual([m['frame_id'] for m in kept if 'image' in m], [f'f{i}' for i in range(8 - MAX_IMAGES, 8)])
        self.assertIn('zoom', kept[4]['text'])
        kept = fit(messages, 4_000)
        self.assertEqual(kept[0]['text'], '现在的任务')
        self.assertEqual([m['role'] for m in kept], ['user'] + ['assistant', 'tool'] * (len(kept) // 2))
        self.assertEqual(kept[-1]['frame_id'], 'f7')
        self.assertIn('image', kept[-1])
        self.assertEqual(len(messages), 19)
        with self.assertRaises(QwenError):
            fit(messages, 300)

    def test_only_loopback_and_no_implicit_credentials_or_proxy(self):
        for endpoint in ('http://example.org/v1', 'http://0.0.0.0:8000',
                         'http://localhost@127.0.0.1', 'https://127.0.0.1:8000'):
            with self.subTest(endpoint=endpoint), self.assertRaises(QwenError):
                QwenClient(endpoint, 'local-qwen', api_key='fixture-key')
        self.connect.assert_not_called()
        sock = self.wire(http_response(completion('先看。', LOOK)))
        with patch('os.environ', {'OPENAI_API_KEY': 'fixture-key', 'QWEN_API_KEY': 'fixture-key',
                                  'HTTP_PROXY': 'http://proxy.invalid:1234'}):
            self.decide()
        self.assertEqual(self.connect.call_args.args[0], ('127.0.0.1', 8000))
        self.assertNotIn('authorization', sock.request()[1])

    def test_http_errors_do_not_redirect_or_disclose_secrets(self):
        client = QwenClient('http://localhost', 'local-qwen', api_key='fixture-key')
        for status, headers in (('302 Found', 'Location: http://example.org/\r\n'), ('401 Unauthorized', '')):
            with self.subTest(status=status):
                sock = self.wire(http_response(b'fixture-key; private prompt', status=status, extra_headers=headers))
                with self.assertRaisesRegex(QwenError, status.split()[0]) as raised:
                    self.decide(client=client)
                self.assertNotIn('fixture-key', str(raised.exception))
                self.assertNotIn('private prompt', str(raised.exception))
                self.assertEqual(sock.request()[1]['authorization'], 'bearer fixture-key')
                self.connect.assert_called_once()

    def test_response_size_limit(self):
        body = completion('先看。', LOOK)
        client = QwenClient('http://localhost', 'local-qwen', max_response_bytes=len(body))
        self.wire(http_response(body))
        self.assertEqual(self.decide(client=client)['call'], LOOK)
        self.wire(http_response(body + b' '))
        with self.assertRaises(QwenError):
            self.decide(client=client)

    def test_wall_deadline_aborts_waiting_for_model_body(self):
        reader = StalledReader(b'HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n')
        sock = self.wire(reader)
        reader.stopped = sock.stopped
        with self.assertRaisesRegex(QwenError, 'timed out'):
            self.decide(timeout=.05)
        self.assertTrue(sock.stopped.is_set())
        self.assertTrue(sock.closed)


if __name__ == '__main__':
    unittest.main()
