import base64
import io
import json
import threading
import unittest
from unittest.mock import patch

from su17_agent.qwen import QwenClient, QwenError
from su17_agent.tools import schemas


CONTEXT = {'user_instruction': '拍一张前视图'}
LOOK = {'name': 'look', 'arguments': {}}
SPEAK = {'name': 'speak', 'arguments': {'text': '收到。'}}


def completion(action, *, finish_reason='stop'):
    return json.dumps({'choices': [{'finish_reason': finish_reason,
                                   'message': {'content': json.dumps(action)}}]}).encode()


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
        self.client = QwenClient('http://localhost:8000/v1', 'local-qwen', enable_thinking=False)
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

    def decide(self, *, client=None, context=CONTEXT, tools=None, image=None, timeout=2):
        return (client or self.client).decide(context, tools=self.tools if tools is None else tools,
                                             image=image, timeout=timeout)

    def test_default_request_constrains_one_tool_or_speech(self):
        sock = self.wire(http_response(completion(LOOK)))
        self.assertEqual(self.decide(), LOOK)
        first, _, request = sock.request()
        self.assertEqual(first, 'POST /v1/chat/completions HTTP/1.1')
        self.assertEqual(request['chat_template_kwargs']['enable_thinking'], False)
        branches = request['structured_outputs']['json']['anyOf']
        by_name = {b['properties']['name']['enum'][0]: b for b in branches}
        self.assertEqual(set(by_name), {'look', 'speak'})
        self.assertFalse(by_name['look']['properties']['arguments']['additionalProperties'])
        self.wire(http_response(completion(SPEAK)))
        self.assertEqual(self.decide(tools=[]), SPEAK)

    def test_private_reasoning_precedes_action_and_is_not_returned(self):
        client = QwenClient('http://localhost:8000', 'local-qwen', enable_thinking=False,
                            action_reasoning=True)
        sock = self.wire(http_response(completion({'reasoning': '先拍当前视角。', **LOOK})))
        self.assertEqual(self.decide(client=client), LOOK)
        request = sock.request()[2]
        for branch in request['structured_outputs']['json']['anyOf']:
            self.assertEqual(list(branch['properties']), ['reasoning', 'name', 'arguments'])
            self.assertEqual(branch['required'], ['reasoning', 'name', 'arguments'])
        for action in (LOOK, {'reasoning': ' ' * 5, **LOOK}, {'reasoning': 'x' * 181, **LOOK}):
            self.wire(http_response(completion(action)))
            with self.assertRaises(QwenError):
                self.decide(client=client)

    def test_truncated_reasoning_retries_once_without_private_note(self):
        client = QwenClient('http://localhost:8000', 'local-qwen', action_reasoning=True)
        with patch.object(client, '_post', side_effect=[completion(LOOK, finish_reason='length'),
                                                       completion(SPEAK)]) as post:
            self.assertEqual(self.decide(client=client), SPEAK)
        first, second = [call.args for call in post.call_args_list]
        self.assertEqual(first[1], second[1])
        for request, reasoning in ((first[0], True), (second[0], False)):
            branches = json.loads(request)['structured_outputs']['json']['anyOf']
            self.assertTrue(all(('reasoning' in branch['required']) == reasoning for branch in branches))

    def test_image_note_is_only_requested_with_an_attachment(self):
        client = QwenClient('http://localhost:8000', 'local-qwen', action_reasoning=True, image_notes=True)
        reply = {'reasoning': '对照可见区域。', **LOOK}
        for image in (b'\xff\xd8\xff\xd9', None):
            action = {'observation': '右侧有候选，边缘被遮挡。', **reply} if image else reply
            sock = self.wire(http_response(completion(action)))
            self.assertEqual(self.decide(client=client, image=image),
                             {k: v for k, v in action.items() if k != 'reasoning'})
            branch = sock.request()[2]['structured_outputs']['json']['anyOf'][0]
            expected = ['observation'] if image else []
            self.assertEqual(branch['required'], expected + ['reasoning', 'name', 'arguments'])

    def test_rejects_multiple_unknown_invalid_or_truncated_actions(self):
        for action, finish_reason in (([LOOK, LOOK], 'stop'), ({**LOOK, 'name': 'turn'}, 'stop'),
                                      ({**LOOK, 'arguments': []}, 'stop'),
                                      ({**SPEAK, 'arguments': {'text': ''}}, 'stop'), (LOOK, 'length')):
            with self.subTest(action=action, finish_reason=finish_reason), self.assertRaises(QwenError):
                self.wire(http_response(completion(action, finish_reason=finish_reason)))
                self.decide()

    def test_history_is_trimmed_in_pairs_and_only_one_image_is_attached(self):
        conversation = [{'user': f'question {i}' + 'a' * 800, 'assistant': {'text': f'answer {i}'}}
                        for i in range(8)]
        steps = [{'tool_call': {'call_id': f'c{i}', 'name': 'look'},
                  'tool_result': {'call_id': f'c{i}', 'reason': 'b' * 700,
                                  'request_id': 'must-not-leak'}} for i in range(8)]
        steps[0]['tool_call']['name'] = 'turn'
        steps[0]['tool_result'].update(tool='turn', status='succeeded', action_id='a1',
                                       finished_ns=200, actual_yaw_delta_deg=-15.)
        context = {**CONTEXT, 'conversation': conversation, 'tool_steps': steps}
        jpeg = b'\xff\xd8\xff\xd9'
        sock = self.wire(http_response(completion(SPEAK)))
        self.decide(context=context, image=jpeg)
        text, image = sock.request()[2]['messages'][-1]['content']
        self.assertEqual(image, {'type': 'image_url', 'image_url': {
            'url': 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode('ascii'),
        }})
        trimmed = json.loads(text['text'])['context']
        self.assertEqual(trimmed['user_instruction'], CONTEXT['user_instruction'])
        self.assertEqual(trimmed['completed_actions_this_turn'], [dict(
            tool='turn', action_id='a1', finished_ns=200, actual_yaw_delta_deg=-15.)])
        self.assertNotIn('c0', [step['tool_call']['call_id'] for step in trimmed['tool_steps']])
        self.assertNotIn('must-not-leak', text['text'])
        expected_steps = [dict(step, tool_result={k: v for k, v in step['tool_result'].items()
                                                 if k != 'request_id'}) for step in steps]
        for key, original in (('conversation', conversation), ('tool_steps', expected_steps)):
            with self.subTest(key=key):
                retained = trimmed[key]
                self.assertLess(len(retained), 8)
                self.assertEqual(retained, original[len(original) - len(retained):])
                self.assertEqual(len(context[key]), 8)
        self.assertTrue(trimmed['tool_steps'])

    def test_larger_context_retains_more_dialogue_with_the_same_image(self):
        context = {**CONTEXT, 'conversation': [
            {'user': str(i) + '这是一段已记录的历史。' * 55, 'assistant': {'text': '保留可用证据。'}}
            for i in range(12)]}
        lengths = []
        for context_tokens in (8192, 16384):
            client = QwenClient('http://localhost:8000', 'local-qwen', context_tokens=context_tokens)
            sock = self.wire(http_response(completion(LOOK)))
            self.decide(client=client, context=context, image=b'\xff\xd8\xff\xd9')
            content = sock.request()[2]['messages'][-1]['content']
            self.assertEqual([item['type'] for item in content], ['text', 'image_url'])
            lengths.append(len(json.loads(content[0]['text'])['context']['conversation']))
        self.assertGreater(lengths[1], lengths[0])

    def test_all_tools_fit_visual_followup_with_coverage_and_action_receipts(self):
        tool_names = {'look', 'turn', 'zoom', 'range', 'review', 'read_status', 'forward', 'climb', 'hover'}
        epoch = 'epoch-' + '0' * 32
        context = dict(user_instruction='请找一下周围有没有一块带文字的牌子。',
                       session_id='session-' + '1' * 32, task_id='task-' + '2' * 32,
                       state=dict(mode='airborne_hold', pose_valid=True, pose_epoch=epoch,
                                  stamp_ns=1234567890, heading_deg=-90., position_m=[.012, .034, -1.278],
                                  position_hold_confirmed=True, action_authorized=True,
                                  translation_authorized=True, startup_box_m={'min': [-1, -1, -2], 'max': [1, 1, 0]}),
                       attachment_frame_id='f8', attachment_historical=False,
                       latest_confirmed_action=dict(action_id='a15', operation='turn', finished_ns=1234577890,
                                                    historical=False),
                       budget=dict(model_calls_left=20, seconds_left=605., speak_only=False),
                       unavailable_tools={}, tool_steps=[])
        observations = []
        for i in range(8):
            call_id, action_id, frame_id = f'c{2*i+1}', f'a{2*i+1}', f'f{i+1}'
            observations.append(dict(frame_id=frame_id, stamp_ns=1234567890+i, pose_epoch=epoch,
                                     heading_deg=i * 45., after_action_id=action_id,
                                     historical=False, current_epoch=True))
            context['tool_steps'].append(dict(tool_call=dict(call_id=call_id, name='turn',
                                                           arguments={'yaw_delta_deg': 45}),
                                              tool_result=dict(call_id=call_id, tool='turn', status='succeeded',
                                                               action_id=action_id, finished_ns=1234567890+i,
                                                               actual_yaw_delta_deg=45., request_id='private-uuid')))
            look_id = f'c{2*i+2}'
            context['tool_steps'].append(dict(tool_call=dict(call_id=look_id, name='look', arguments={}),
                                              tool_result=dict(call_id=look_id, tool='look', status='succeeded',
                                                               evidence_id=frame_id, after_action_id=action_id,
                                                               frame=dict(frame_id=frame_id, stamp_ns=1234567890+i,
                                                                          intrinsics={'fx': 1.},
                                                                          camera_to_local=[[0]*4]*4))))
        context['memory'] = {'observations': observations, 'evidence': [entry['frame_id'] for entry in observations]}
        sock = self.wire(http_response(completion(LOOK)))
        self.assertEqual(self.decide(context=context, tools=schemas(tool_names, frame_ids=tuple(context['memory']['evidence'])),
                                     image=b'\xff\xd8\xff\xd9'), LOOK)
        text = sock.request()[2]['messages'][-1]['content'][0]['text']
        payload = json.loads(text)
        self.assertEqual({tool['name'] for tool in payload['tools']}, tool_names | {'speak'})
        self.assertNotIn('private-uuid', text)
        self.assertNotIn('camera_to_local', text)
        self.assertNotIn(epoch, text)
        self.assertEqual(payload['context']['completed_actions_this_turn'][-1]['action_id'], 'a15')
        self.assertEqual(payload['context']['memory']['observations'][-1]['after_action_id'], 'a15')
        self.assertEqual(payload['context']['attachment_frame_id'], 'f8')

    def test_only_loopback_and_no_implicit_credentials_or_proxy(self):
        for endpoint in ('http://example.org/v1', 'http://0.0.0.0:8000',
                         'http://localhost@127.0.0.1', 'https://127.0.0.1:8000'):
            with self.subTest(endpoint=endpoint), self.assertRaises(QwenError):
                QwenClient(endpoint, 'local-qwen', api_key='fixture-key')
        self.connect.assert_not_called()
        sock = self.wire(http_response(completion(LOOK)))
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

    def test_response_size_limit_on_valid_constrained_reply(self):
        body = completion(LOOK)
        client = QwenClient('http://localhost', 'local-qwen', max_response_bytes=len(body))
        self.wire(http_response(body))
        self.assertEqual(self.decide(client=client), LOOK)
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
