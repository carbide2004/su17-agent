import unittest

from iris_agent.tools import parse_call, schemas


class ToolSchemaTests(unittest.TestCase):
    def test_first_observation_accepts_empty_arguments(self):
        allowed = {'observe'}
        tool, = schemas(allowed, settled_actions=())
        self.assertEqual(tool['function']['parameters']['properties'], {})
        call = {'name': 'observe', 'arguments': {}}
        self.assertEqual(parse_call(call, allowed), ('observe', {}))

    def test_observation_schema_only_offers_ids_of_settled_actions(self):
        tool, = schemas({'observe'}, settled_actions=('a2', 'a5'))
        after = tool['function']['parameters']['properties']['after_action_id']
        self.assertEqual(after['anyOf'][0]['enum'], ['a2', 'a5'])
        self.assertEqual(after['anyOf'][1], {'type': 'null'})
        call = {'name': 'observe', 'arguments': {'after_action_id': None}}
        self.assertEqual(parse_call(call, {'observe'}), ('observe', {}))

    def test_required_motion_argument_is_never_coerced(self):
        for value in ('20', None, True, 90):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'yaw_delta_deg'):
                parse_call({'name': 'look', 'arguments': {'yaw_delta_deg': value}}, {'look'})
