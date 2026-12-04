from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import vlc_control as vc


def _cat(name: str, score: float):
    return SimpleNamespace(category_name=name, score=score)


class TestHoldTimer(unittest.TestCase):
    def test_triggers_once_after_hold_and_respects_cooldown(self):
        timer = vc.HoldTimer(hold_seconds=0.3, cooldown_seconds=1.0, grace_seconds=0.1)
        self.assertFalse(timer.update(True, 0.0)[0])
        self.assertFalse(timer.update(True, 0.2)[0])
        triggered, prog = timer.update(True, 0.35)
        self.assertTrue(triggered)
        self.assertEqual(prog, 1.0)

        # Still holding: should not re-trigger
        self.assertFalse(timer.update(True, 0.5)[0])
        self.assertFalse(timer.update(True, 1.5)[0])

        # Release and re-press after cooldown
        self.assertFalse(timer.update(False, 1.6)[0])
        self.assertFalse(timer.update(False, 1.8)[0])
        self.assertFalse(timer.update(True, 1.9)[0])
        self.assertTrue(timer.update(True, 2.25)[0])

    def test_grace_period_preserves_progress_and_expired_gap_resets(self):
        timer = vc.HoldTimer(hold_seconds=0.4, grace_seconds=0.15)
        timer.update(True, 0.0)
        timer.update(True, 0.25)
        # Brief drop inside grace window
        _, prog = timer.update(False, 0.32)
        self.assertGreater(prog, 0.5)
        # Long gap past grace window resets
        self.assertFalse(timer.update(True, 1.0)[0])
        self.assertTrue(timer.update(True, 1.45)[0])


class TestHandGestureTrigger(unittest.TestCase):
    def test_open_palm_resumes_and_closed_fist_pauses(self):
        trig = vc.HandGestureTrigger(
            min_confidence=0.6,
            hold_seconds=0.3,
            cooldown_seconds=1.0,
        )
        open_res = SimpleNamespace(
            gestures=[[_cat("Open_Palm", 0.85)]],
            hand_landmarks=[],
        )
        fist_res = SimpleNamespace(
            gestures=[[_cat("Closed_Fist", 0.90)]],
            hand_landmarks=[],
        )

        # Hold Open_Palm -> resume
        self.assertIsNone(trig.evaluate(open_res, 0.0).action)
        st = trig.evaluate(open_res, 0.35)
        self.assertEqual(st.action, "resume")
        self.assertEqual(st.detected_gesture, "Open_Palm")

        # Hold Closed_Fist -> pause
        self.assertIsNone(trig.evaluate(fist_res, 0.5).action)
        st = trig.evaluate(fist_res, 0.85)
        self.assertEqual(st.action, "pause")
        self.assertEqual(st.detected_gesture, "Closed_Fist")

        # Unrelated gesture does nothing
        victory = SimpleNamespace(
            gestures=[[_cat("Victory", 0.95)]],
            hand_landmarks=[],
        )
        self.assertIsNone(trig.evaluate(victory, 2.5).action)


class TestVLCController(unittest.TestCase):
    def test_http_state_aware_pause_and_resume(self):
        with patch.object(vc.requests.Session, "get") as mock_get:
            resp_playing = MagicMock(status_code=200)
            resp_playing.json.return_value = {"state": "playing"}
            resp_paused = MagicMock(status_code=200)
            resp_paused.json.return_value = {"state": "paused"}

            mock_get.return_value = resp_playing
            ctrl = vc.VLCController(mode="http", password="secret")
            self.assertEqual(ctrl.active_backend, "http")

            # resume() while already playing should NOT toggle
            mock_get.side_effect = [resp_playing, resp_playing]
            ok, msg = ctrl.resume()
            self.assertTrue(ok)
            self.assertIn("Ya estaba reproduciendo", msg)

            # pause() while playing sends pl_pause
            mock_get.side_effect = [resp_playing, resp_playing, resp_paused]
            ok, msg = ctrl.pause()
            self.assertTrue(ok)
            self.assertIn("Pausado", msg)

            # pause() while already paused should NOT toggle
            mock_get.side_effect = [resp_paused, resp_paused]
            ok, msg = ctrl.pause()
            self.assertTrue(ok)
            self.assertIn("Ya estaba en pausa", msg)

            # resume() while paused sends pl_pause
            mock_get.side_effect = [resp_paused, resp_paused, resp_playing]
            ok, msg = ctrl.resume()
            self.assertTrue(ok)
            self.assertIn("Reanudado", msg)

    def test_mediakey_fallback_avoids_duplicate_actions(self):
        with patch.object(vc.requests.Session, "get", side_effect=vc.requests.ConnectionError):
            with patch.object(vc, "send_windows_media_play_pause", return_value=True) as mock_key:
                ctrl = vc.VLCController(mode="auto")
                self.assertEqual(ctrl.active_backend, "mediakey")

                # Pause sends media key once; repeated pause does not resend
                self.assertTrue(ctrl.pause()[0])
                self.assertTrue(ctrl.pause()[0])
                self.assertEqual(mock_key.call_count, 1)

                # Resume sends media key once; repeated resume does not resend
                self.assertTrue(ctrl.resume()[0])
                self.assertTrue(ctrl.resume()[0])
                self.assertEqual(mock_key.call_count, 2)


class TestOverlayAndConfig(unittest.TestCase):
    def test_draw_overlay_runs_on_blank_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        btn = vc.draw_overlay(
            frame=frame,
            vlc_backend="mediakey",
            hand_status=vc.HandStatus(detected_gesture="Open_Palm", progress=0.5),
            last_event="Test",
            last_event_time=1.0,
            now=1.5,
        )
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual(len(btn), 4)

    def test_config_roundtrip_and_cli_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            cfg = vc.AppConfig(vlc_mode="http", vlc_port=9090, vlc_password="abc")
            vc.save_config(path, cfg)
            loaded = vc.load_config(path)
            self.assertEqual(loaded.vlc_mode, "http")
            self.assertEqual(loaded.vlc_port, 9090)
            self.assertEqual(loaded.vlc_password, "abc")

            args = vc.build_arg_parser().parse_args(["--vlc-port", "8081"])
            merged = vc.merge_args_into_config(loaded, args)
            self.assertEqual(merged.vlc_port, 8081)
            self.assertEqual(merged.vlc_password, "abc")

    def test_vlc_test_connection_messages(self):
        with patch.object(vc.requests.Session, "get") as mock_get:
            ok_resp = MagicMock(status_code=200)
            ok_resp.json.return_value = {"state": "playing"}
            unauth_resp = MagicMock(status_code=401)

            mock_get.return_value = ok_resp
            ctrl = vc.VLCController(mode="http")
            ok, msg = ctrl.test_connection()
            self.assertTrue(ok)
            self.assertIn("playing", msg)

            mock_get.return_value = unauth_resp
            ok, msg = ctrl.test_connection()
            self.assertFalse(ok)
            self.assertIn("401", msg)


if __name__ == "__main__":
    unittest.main()
