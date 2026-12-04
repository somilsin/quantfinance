import unittest

import numpy as np

from screener import screen


class ScreenerTests(unittest.TestCase):
    def test_finds_planted_pair_and_never_reads_future_rows(self):
        rng = np.random.default_rng(90)
        n, cut = 500, 400
        driver = 100 + np.cumsum(rng.normal(0, .4, n))
        outsider = 100 + np.cumsum(rng.normal(0, .4, n))
        noise = np.zeros(n)
        for index in range(1, n):
            noise[index] = 0.75*noise[index-1] + rng.normal(0, .2)
        panel = np.c_[driver, 10+1.2*driver+noise, outsider]
        results = screen(panel, cut)
        self.assertEqual([(row['x'], row['y']) for row in results], [(0, 1)])
        changed = panel.copy()
        changed[cut:] = np.nan
        self.assertEqual(results, screen(changed, cut))


if __name__ == '__main__':
    unittest.main()
