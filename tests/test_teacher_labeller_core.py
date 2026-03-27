import unittest

from src.teacher_labeller import extract_label, normalize_observation, parse_instruction


class TeacherLabellerCoreTests(unittest.TestCase):
    def test_extract_label_accepts_clean_output(self):
        label = extract_label(
            "<|thought|>The user is on a sign-in page and has clicked into the email field."
            "<|response|>I found the sign-in form and we are ready to enter the email address."
        )
        self.assertIsNotNone(label)
        assert label is not None
        self.assertIn("sign-in page", label.thought)

    def test_extract_label_rejects_template_leakage(self):
        label = extract_label(
            "<|thought|>: A brief thought about what the user did or what's happening."
            "<|response|>In the example, the user clicked the email field."
        )
        self.assertIsNone(label)

    def test_parse_instruction_prefers_specific_nested_goal(self):
        instruction = parse_instruction('{"high_level":"log in","low_level":"enter email"}')
        self.assertEqual(instruction, "enter email")

    def test_normalize_observation_falls_back_when_empty(self):
        self.assertEqual(normalize_observation(""), "[observation unavailable]")


if __name__ == "__main__":
    unittest.main()
