import unittest
from monitor import GripMonitor, Sample


class MonitorTests(unittest.TestCase):
    def test_pre_start_sample_is_rejected(self):
        monitor = GripMonitor()
        monitor.start(2.0)
        self.assertEqual(monitor.update(Sample(1.99, (26,) * 4, (8,) * 4)), "FAULT")
        self.assertEqual(monitor.reason, "TIMING_OR_STALE_DATA")

    def holding(self):
        m = GripMonitor()
        self.assertTrue(m.start(0))
        for i in range(5):
            m.update(Sample(i * .02, (26,) * 4, (8,) * 4))
        self.assertEqual(m.state, "HOLDING")
        return m

    def test_normal(self):
        self.assertTrue(self.holding().transport_allowed)

    def test_no_premature_transport(self):
        m = GripMonitor(); m.start(0)
        m.update(Sample(0, (26,) * 4, (8,) * 4))
        self.assertFalse(m.transport_allowed)

    def test_slip_latches_and_never_releases(self):
        m = self.holding()
        for t in [.10, .12, .14]:
            m.update(Sample(t, (26,) * 4, (8,) * 4, .5))
        self.assertEqual(m.reason, "SLIP_DETECTED")
        m.update(Sample(.16, (26,) * 4, (8,) * 4))
        self.assertFalse(m.transport_allowed)
        self.assertEqual(m.command, "KEEP_GRIP_STOP_ROBOT")

    def test_short_slip_pulse(self):
        m = self.holding()
        m.update(Sample(.10, (26,) * 4, (8,) * 4, .5))
        m.update(Sample(.12, (26,) * 4, (8,) * 4, 0))
        self.assertEqual(m.state, "HOLDING")

    def test_contact_loss(self):
        m = self.holding(); m.update(Sample(.1, (26, 26, 26, 10), (8,) * 4))
        self.assertEqual(m.reason, "CONTACT_LOSS_OR_IMBALANCE")

    def test_low_pressure(self):
        m = self.holding(); m.update(Sample(.1, (26,) * 4, (8,) * 4, pressure_ok=False))
        self.assertEqual(m.reason, "LOW_PRESSURE")

    def test_nan(self):
        m = self.holding(); m.update(Sample(.1, (float('nan'), 26, 26, 26), (8,) * 4))
        self.assertEqual(m.reason, "INVALID_SENSOR")

    def test_over_force(self):
        m = self.holding(); m.update(Sample(.1, (36,) * 4, (8,) * 4))
        self.assertEqual(m.reason, "OVER_FORCE")

    def test_stale(self):
        m = self.holding(); m.update(Sample(.3, (26,) * 4, (8,) * 4))
        self.assertEqual(m.reason, "TIMING_OR_STALE_DATA")

    def test_stroke_mismatch(self):
        m = self.holding(); m.update(Sample(.1, (26,) * 4, (8, 8, 8, 9)))
        self.assertEqual(m.reason, "TRAVEL_MISMATCH")

    def test_reset_requires_rest(self):
        m = self.holding(); m.fault('TEST')
        self.assertFalse(m.reset())
        self.assertTrue(m.reset(safe_at_rest=True))
        self.assertEqual(m.state, 'IDLE')

    def test_missing_channel(self):
        m = self.holding(); m.update(Sample(.1, (26, 26), (8,) * 4))
        self.assertEqual(m.reason, 'CHANNEL_COUNT')

    def test_close_timeout(self):
        m = GripMonitor(); m.start(0)
        for i in range(202):
            m.update(Sample(i * .02, (0,) * 4, (0,) * 4))
        self.assertEqual(m.reason, 'CLOSE_TIMEOUT')


if __name__ == '__main__':
    unittest.main(verbosity=2)
