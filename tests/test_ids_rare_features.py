"""Causal packet features retain protocol evidence around timestamp disorder."""

import unittest

from scripts.audit_ids_rare_features import packet_vectors


def row(frame, time, protocol="1"):
    return {
        "frame.number": str(frame),
        "frame.time_epoch": time,
        "ip.proto": protocol,
        "frame.len": "64",
        "ip.ttl": "64",
        "tcp.flags": "",
        "arp.opcode": "",
        "icmp.type": "8",
    }


class RareFeatureTests(unittest.TestCase):
    def test_previous_frames_only(self):
        vectors = list(packet_vectors([row(1, "1"), row(2, "1.5"), row(3, "3")]))
        self.assertEqual([item[2][-1] for item in vectors], [0, 1, 0])
        self.assertEqual(vectors[0][2][:4], (1, 0, 0, 0))

    def test_regression_retains_protocol_and_marks_window_missing(self):
        vectors = list(packet_vectors([row(1, "2"), row(2, "1"), row(3, "3.1")]))
        self.assertIsNone(vectors[1][2][-1])
        self.assertEqual(vectors[1][2][0], 1)
        self.assertEqual(vectors[2][2][-1], 0)

    def test_nonfinite_time_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid packet timestamp"):
            list(packet_vectors([row(1, "NaN")]))
