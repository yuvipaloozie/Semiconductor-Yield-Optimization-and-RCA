from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class ReplayTest(unittest.TestCase):
    def test_play_pause_reset(self):
        app = Path(__file__).resolve().parents[1] / "app.py"
        ui = AppTest.from_file(str(app), default_timeout=15).run()
        self.assertFalse(ui.exception)
        start = ui.session_state["pos"]
        ui.button[0].click().run()
        self.assertTrue(ui.session_state["playing"])
        self.assertEqual(ui.session_state["pos"], start + 1)
        ui.button[0].click().run()
        self.assertFalse(ui.session_state["playing"])
        self.assertEqual(ui.session_state["pos"], start + 1)
        ui.button[1].click().run()
        self.assertEqual(ui.session_state["pos"], 1)
        self.assertFalse(ui.exception)
        self.assertEqual([m.value for m in ui.metric[1:]], ["100.0%", "—"])

        # October starts with one false alarm and two missed failures.
        for pos, accuracy, recall in [(15, "86.7%", "0.0%"), (20, "85.0%", "0.0%")]:
            ui.session_state["pos"] = pos
            ui.run()
            self.assertEqual([m.value for m in ui.metric[1:]], [accuracy, recall])
