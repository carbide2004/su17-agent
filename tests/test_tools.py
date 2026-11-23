from types import SimpleNamespace
import unittest

from su17_agent.tools import TOOL_NAMES, BodyState, ToolExecutor, body_displacement, move_target, parse_call, schemas


class ToolSchemaTests(unittest.TestCase):
    def test_first_observation_accepts_empty_arguments(self):
        allowed = {'look'}
        tool, = schemas(allowed)
        self.assertEqual(tool['function']['parameters']['properties'], {})
        call = {'name': 'look', 'arguments': {}}
        self.assertEqual(parse_call(call, allowed), ('look', {}))

    def test_observation_rejects_even_a_known_action_id_or_null(self):
        for value in ('a2', None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'unrecognized fields'):
                parse_call({'name': 'look', 'arguments': {'after_action_id': value}}, {'look'})

    def test_required_motion_argument_is_never_coerced(self):
        for value in ('20', None, True, 90, 0, float('nan')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'yaw_delta_deg'):
                parse_call({'name': 'turn', 'arguments': {'yaw_delta_deg': value}}, {'turn'})
        with self.assertRaises(ValueError):
            parse_call({'name': 'look', 'arguments': {'yaw_delta_deg': 20}}, {'look'})

    def test_only_forward_and_vertical_translation_exist(self):
        self.assertEqual({'forward', 'climb', 'turn', 'hover'} - TOOL_NAMES, set())
        self.assertFalse({'move', 'left', 'right', 'back'} & TOOL_NAMES)
        for name, key, good, bad in (('forward', 'distance_m', .3, (-.1, 0, .6, True)),
                                     ('climb', 'up_m', -.3, (0, .01, -.6, True))):
            self.assertEqual(parse_call({'name': name, 'arguments': {key: good}}, {name}), (name, {key: good}))
            for value in bad:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    parse_call({'name': name, 'arguments': {key: value}}, {name})
        target = move_target((1, 2, -1), 90, .1, .3)
        for actual, expected in zip(target, (1., 2.1, -1.3)):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(body_displacement((1, 2, -1), target, 90).values(), (.1, .3)):
            self.assertAlmostEqual(actual, expected)

    def test_translation_needs_permission_from_both_operator_and_bridge(self):
        task = SimpleNamespace(frames={})
        state = BodyState('airborne_hold', True, 'p1', 100, 0., (0., 0., -1.), True, True,
                          translation_authorized=True, startup_box_m={'min': [-1, -1, -2], 'max': [1, 1, 0]})
        default = ToolExecutor.allowed(task, state)
        self.assertIn('turn', default)
        self.assertFalse({'forward', 'climb'} & default)
        self.assertLessEqual({'forward', 'climb'}, ToolExecutor.allowed(task, state, motion_allowed=True))
        denied = BodyState('airborne_hold', True, 'p1', 100, 0., (0., 0., -1.), True, True)
        self.assertFalse({'forward', 'climb'} & ToolExecutor.allowed(task, denied, motion_allowed=True))

    def test_zoom_and_range_use_original_known_frames(self):
        for tool in schemas({'zoom', 'range'}, frame_ids=('f1', 'f2')):
            props = tool['function']['parameters']['properties']
            self.assertEqual(props['frame_id']['enum'], ['f1', 'f2'])
        with self.assertRaisesRegex(ValueError, 'positive width'):
            parse_call({'name': 'zoom', 'arguments': {'frame_id': 'f1', 'roi': [.5, .5, .25, .75]}}, {'zoom'})
