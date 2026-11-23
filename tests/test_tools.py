from types import SimpleNamespace
import unittest

from su17_agent.tools import BodyState, ToolExecutor, body_displacement, move_target, parse_call, schemas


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

    def test_absolute_and_relative_turn_expose_only_one_argument(self):
        for absolute, field, good, bad in (
                (False, 'yaw_delta_deg', 45, 90), (True, 'target_heading_deg', 360, 361)):
            with self.subTest(absolute=absolute):
                schema, = schemas({'turn'}, absolute_turn=absolute)
                other = 'yaw_delta_deg' if absolute else 'target_heading_deg'
                self.assertEqual(set(schema['function']['parameters']['properties']), {field})
                valid = dict(name='turn', arguments={field: good})
                self.assertEqual(parse_call(valid, {'turn'}, absolute_turn=absolute), ('turn', valid['arguments']))
                for args in ({field: bad}, {field: good, other: 30}, {field: True}):
                    with self.assertRaises(ValueError):
                        parse_call(dict(name='turn', arguments=args), {'turn'}, absolute_turn=absolute)

    def test_move_limits_vector_and_uses_body_axes(self):
        call = {'name': 'move', 'arguments': {'front_m': .3, 'right_m': .4, 'up_m': 0}}
        self.assertEqual(parse_call(call, {'move'}), ('move', call['arguments']))
        for bad in ({'front_m': .5}, {'front_m': 0, 'right_m': 0}, {'front_m': True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_call({**call, 'arguments': call['arguments'] | bad}, {'move'})
        target = move_target((1, 2, -1), 90, .1, .2, .3)
        for actual, expected in zip(target, (.8, 2.1, -1.3)):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(body_displacement((1, 2, -1), target, 90).values(), (.1, .2, .3)):
            self.assertAlmostEqual(actual, expected)

    def test_translation_needs_permission_from_both_operator_and_bridge(self):
        task = SimpleNamespace(frames={})
        state = BodyState('airborne_hold', True, 'p1', 100, 0., (0., 0., -1.), True, True,
                          translation_authorized=True, startup_box_m={'min': [-1, -1, -2], 'max': [1, 1, 0]})
        default = ToolExecutor.allowed(task, state)
        self.assertIn('turn', default)
        self.assertNotIn('move', default)
        self.assertIn('move', ToolExecutor.allowed(task, state, motion_allowed=True))
        denied = BodyState('airborne_hold', True, 'p1', 100, 0., (0., 0., -1.), True, True)
        self.assertNotIn('move', ToolExecutor.allowed(task, denied, motion_allowed=True))

    def test_zoom_and_range_use_original_known_frames(self):
        for tool in schemas({'zoom', 'range'}, frame_ids=('f1', 'f2')):
            props = tool['function']['parameters']['properties']
            self.assertEqual(props['frame_id']['enum'], ['f1', 'f2'])
        with self.assertRaisesRegex(ValueError, 'positive width'):
            parse_call({'name': 'zoom', 'arguments': {'frame_id': 'f1', 'roi': [.5, .5, .25, .75]}}, {'zoom'})
