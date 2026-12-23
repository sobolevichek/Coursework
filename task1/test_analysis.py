import unittest
import numpy as np
from analyze import estimate, prepare


class TestRates(unittest.TestCase):
    def test_known_frequencies_with_drift_and_pulse(self):
        t = np.arange(120*200)/200
        for bpm in (9, 15, 24, 30):
            with self.subTest(bpm=bpm):
                x = 20 + .3*np.sin(2*np.pi*bpm*t/60) + .002*t + .05*np.sin(2*np.pi*1.2*t)
                rate, spectrum, _, _, _, accepted, _ = estimate(prepare(x)[300:900])
                self.assertTrue(accepted)
                self.assertAlmostEqual(rate, bpm, delta=.25)
                self.assertAlmostEqual(spectrum, bpm, delta=.51)

    def test_constant_signal(self):
        rate, _, _, _, _, accepted, _ = estimate(prepare(np.ones(24000))[300:900])
        self.assertTrue(np.isnan(rate))
        self.assertFalse(accepted)


if __name__ == "__main__":
    unittest.main()
