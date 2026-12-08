import unittest

from su17_agent.tools import TOOL_NAMES, BodyState, ToolExecutor, forward_displacement, move_target, parse_call, schemas


class ToolSchemaTests(unittest.TestCase):
    def test_required_motion_argument_is_never_coerced(self):
        for value in ('20', None, True, 0, float('nan')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'yaw_delta_deg'):
                parse_call({'name': 'turn', 'arguments': {'yaw_delta_deg': value}}, {'turn'})

    def test_only_forward_and_vertical_translation_exist(self):
        self.assertEqual({'forward', 'climb', 'turn', 'hover'} - TOOL_NAMES, set())
        self.assertFalse({'move', 'left', 'right', 'back'} & TOOL_NAMES)
        for value in (.3, -.3):
            self.assertEqual(parse_call({'name': 'climb', 'arguments': {'up_m': value}}, {'climb'})[1], {'up_m': value})
        for value in (0, .01, -.01, .6, -.6, True):
            with self.subTest(up_m=value), self.assertRaises(ValueError):
                parse_call({'name': 'climb', 'arguments': {'up_m': value}}, {'climb'})
        self.assertEqual(parse_call({'name': 'forward', 'arguments': {'distance_m': .3}}, {'forward'}),
                         ('forward', {'distance_m': .3}))
        for value in (-.1, 0, .6, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_call({'name': 'forward', 'arguments': {'distance_m': value}}, {'forward'})
        target = move_target((1, 2, -1), 90, .1)
        for actual, expected in zip(target, (1., 2.1, -1.)):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(forward_displacement((1, 2, -1), target, 90), .1)

    def test_translation_needs_permission_from_both_operator_and_bridge(self):
        state = BodyState('airborne_hold', True, 'p1', 100, 0., (0., 0., -1.), True, True,
                          translation_authorized=True)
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
        with self.assertRaisesRegex(ValueError, '170'):
            parse_call({'name': 'turn', 'arguments': {'yaw_delta_deg': 190}}, {'turn'})

    def test_zoom_and_range_use_original_known_frames(self):
        for tool in schemas({'zoom', 'range'}, frame_ids=('f1', 'f2')):
            props = tool['function']['parameters']['properties']
            self.assertEqual(props['frame_id']['enum'], ['f1', 'f2'])
        with self.assertRaisesRegex(ValueError, 'positive width'):
            parse_call({'name': 'zoom', 'arguments': {'frame_id': 'f1', 'roi': [.5, .5, .25, .75]}}, {'zoom'})

    def test_report_tool_validates_nonempty_text(self):
        self.assertIn('report', TOOL_NAMES)
        self.assertEqual(parse_call({'name': 'report', 'arguments': {'text': '先汇报一下。'}}, {'report'}),
                         ('report', {'text': '先汇报一下。'}))
        for bad in ('', '   ', 'x' * 1001, 123):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_call({'name': 'report', 'arguments': {'text': bad}}, {'report'})
