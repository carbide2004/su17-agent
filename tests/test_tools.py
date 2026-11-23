import unittest

from su17_agent.tools import TOOL_NAMES, BodyState, ToolExecutor, body_displacement, move_target, parse_call, schemas


class ToolSchemaTests(unittest.TestCase):
    def test_required_motion_argument_is_never_coerced(self):
        for value in ('20', None, True, 90, 0, float('nan')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'yaw_delta_deg'):
                parse_call({'name': 'turn', 'arguments': {'yaw_delta_deg': value}}, {'turn'})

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
        state = BodyState('airborne_hold', True, 'p1', 100, 0., (0., 0., -1.), True, True,
                          translation_authorized=True, startup_box_m={'min': [-1, -1, -2], 'max': [1, 1, 0]})
        default = (TOOL_NAMES - ToolExecutor.unavailable({}, state).keys())
        self.assertIn('turn', default)
        self.assertFalse({'forward', 'climb'} & default)
        self.assertLessEqual({'forward', 'climb'}, (TOOL_NAMES - ToolExecutor.unavailable({}, state, motion_allowed=True).keys()))
        denied = BodyState('airborne_hold', True, 'p1', 100, 0., (0., 0., -1.), True, True)
        self.assertFalse({'forward', 'climb'} & (TOOL_NAMES - ToolExecutor.unavailable({}, denied, motion_allowed=True).keys()))

    def test_arguments_to_a_tool_without_parameters_are_ignored(self):
        self.assertEqual(parse_call({'name': 'look', 'arguments': {'yaw_delta_deg': '0'}}, {'look'}), ('look', {}))

    def test_decoding_grammar_does_not_bound_numbers(self):
        turn, = schemas({'turn'})
        self.assertEqual(turn['function']['parameters']['properties']['yaw_delta_deg'], {'type': 'number'})
        with self.assertRaisesRegex(ValueError, '45'):
            parse_call({'name': 'turn', 'arguments': {'yaw_delta_deg': 90}}, {'turn'})

    def test_zoom_and_range_use_original_known_frames(self):
        for tool in schemas({'zoom', 'range'}, frame_ids=('f1', 'f2')):
            props = tool['function']['parameters']['properties']
            self.assertEqual(props['frame_id']['enum'], ['f1', 'f2'])
        with self.assertRaisesRegex(ValueError, 'positive width'):
            parse_call({'name': 'zoom', 'arguments': {'frame_id': 'f1', 'roi': [.5, .5, .25, .75]}}, {'zoom'})
