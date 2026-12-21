"""Verify the human-readable retrieval trace without using a live QA server or history."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "web"))
from qa_service import QAService, _trace_time, _trace_totals


class RetrievalTrace(unittest.TestCase):
    def test_display_applied_filters_not_suggested_dates(self):
        args = {
            "collection": "observations",
            "mode": "count",
            "relative_time": "昨天下午",
            "date_start": "2026-08-13",
            "date_end": "2026-08-13",
            "time_of_day_start": "16:00",
            "time_of_day_end": "16:00",
        }
        filt = {
            "date_start": "2026-09-11",
            "date_end": "2026-09-11",
            "reference_time": "2026-09-14 11:22:12",
            "tod_start": 900,
            "tod_end": 1020,
            "session_ids": ["recording"],
            "place_ids": ["west"],
            "note": "日历昨天(2026-09-13)无巡逻，自动回退到上一巡逻日 2026-09-11",
        }
        summary = {
            "total_records": 8,
            "unique_entity_count": 5,
            "including_group_neighbors": 6,
        }
        raw = {
            "model": "evidence",
            "tool_calls": [
                {
                    "tool": "aggregate_memory",
                    "args": args,
                    "filter": filt,
                    "summary": summary,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "index.sqlite3"
            db.touch()
            qa = QAService(db, Path(tmp) / "isolated.sqlite3")
            codes = ({}, {"west": {"name": "西侧"}}, {"recording": 25})
            with patch.object(qa, "_get_codes", return_value=codes):
                out = qa._enrich_vlm_result(raw, "test")
        text = "\n".join(step["detail"] for step in out["actions"])
        for token in (
            "昨天下午 16:00",
            "2026-09-14 11:22:12",
            "2026-09-13",
            "2026-09-11",
            "15:00–17:00",
            "第 25 期",
            "物体观测记录",
            "物体观测 8 条",
            "区内去重后 5 个",
            "含相邻分区的同组物体共 6 个",
            "0 条引用",
        ):
            self.assertIn(token, text)
        for token in ("2026-08-13", "16:00-16:00", "目标库", "observations"):
            self.assertNotIn(token, text)
        self.assertEqual(len(out["actions"]), 2)
        self.assertTrue(all("count" not in step for step in out["actions"]))
        self.assertEqual(out["tool_calls"], raw["tool_calls"])

    def test_disjoint_sessions_and_boundary_times(self):
        filt = {
            "session_ids": ["a", "b", "d"],
            "dates": ["2026-08-14", "2026-08-27"],
            "tod_start": 0,
            "tod_end": 1440,
        }
        lines = _trace_time({}, filt, {"a": 1, "b": 2, "d": 4})
        self.assertIn("第 1–2、4 期", lines[-1])
        self.assertIn("2026-08-14、2026-08-27", lines[-1])
        self.assertIn("00:00–24:00", lines[-1])

    def test_rolling_window_uses_park_timezone_and_no_sample(self):
        lines = _trace_time({}, {"start_s": 0, "end_s": 1800, "session_ids": []}, {})
        self.assertIn("1970-01-01 08:00:00 至 1970-01-01 08:30:00", lines[-1])
        self.assertIn("无符合时间条件的巡逻", lines[-1])

    def test_absent_totals_are_not_counted_as_zero(self):
        self.assertEqual(_trace_totals({}, None, False), "")
        summary = {"matched_count": 0, "total_records": 20}
        self.assertEqual(_trace_totals(summary, "episodes", False), "事件记录 0 条")
        self.assertEqual(_trace_totals({"total_sessions": 3}, None, False), "巡逻 3 期")

    def test_event_ids_are_not_a_physical_vehicle_count(self):
        summary = {"total_records": 12, "unique_entity_count": 12, "peak_visible": 2}
        text = _trace_totals(summary, "episodes", True)
        self.assertIn("事件记录 12 条", text)
        self.assertNotIn("去重", text)
        self.assertIn("同框最多可见 2 个", text)


if __name__ == "__main__":
    unittest.main()
