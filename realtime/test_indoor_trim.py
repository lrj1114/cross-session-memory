"""Regression cases for preserving uncertain and already outdoor video edges."""

import unittest

from indoor_trim import _edge_frames, _edge_transition


class TestIndoorTrim(unittest.TestCase):
    @staticmethod
    def samples(labels):
        return [
            {"frame": index * 10, "label": label} for index, label in enumerate(labels)
        ]

    def test_preserves_doorway_between_confirmed_indoor_and_outdoor(self):
        samples = self.samples(
            [
                "indoor",
                "indoor",
                "indoor",
                "uncertain",
                "outdoor",
                "outdoor",
                "uncertain",
                "outdoor",
            ]
        )
        self.assertEqual(
            _edge_transition(samples),
            {
                "status": "trimmed",
                "last_indoor_frame": 20,
                "first_outdoor_frame": 40,
                "confirmed_through_frame": 70,
            },
        )

    def test_already_outdoors_leaves_middle_visits_alone(self):
        samples = self.samples(
            [
                "outdoor",
                "outdoor",
                "indoor",
                "indoor",
                "outdoor",
                "outdoor",
                "outdoor",
                "outdoor",
            ]
        )
        self.assertEqual(_edge_transition(samples), {"status": "already_outdoor"})

    def test_unconfirmed_transition_keeps_the_edge(self):
        samples = self.samples(
            [
                "indoor",
                "indoor",
                "indoor",
                "indoor",
                "outdoor",
                "uncertain",
                "uncertain",
                "outdoor",
            ]
        )
        self.assertEqual(
            _edge_transition(samples), {"status": "outdoor_transition_not_found"}
        )

    def test_sampling_is_independent_of_frame_rate_and_bounded(self):
        timestamps = [100.0 + i / 2 for i in range(400)]
        self.assertEqual(_edge_frames(timestamps, tail=False), list(range(0, 181, 2)))
        self.assertEqual(_edge_frames(timestamps, tail=True), list(range(399, 218, -2)))
