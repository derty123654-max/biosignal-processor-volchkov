import unittest
from pathlib import Path

import numpy as np

from signal_processor import filter_signal, detect_events, extract_features, process_biosignal

DATA = Path(__file__).resolve().parents[1] / "test_data"


def synthetic_ecg(fs=250, polarity=1):
    t = np.arange(30 * fs) / fs
    peaks = np.arange(1, 29, dtype=float)
    x = sum(polarity * np.exp(-((t - peak) / 0.018) ** 2) for peak in peaks)
    x += 0.15 * np.sin(2 * np.pi * 0.2 * t)
    return x, peaks


class ProcessorTests(unittest.TestCase):
    def test_filter_frequency_selectivity(self):
        fs = 250
        t = np.arange(60 * fs) / fs
        for hz, low, high in ((0.1, 0, 0.01), (10, 0.95, 1.05), (90, 0, 0.01)):
            with self.subTest(hz=hz):
                original = np.sin(2 * np.pi * hz * t)
                result = filter_signal(original, fs)
                ratio = np.std(result[5*fs:-5*fs]) / np.std(original[5*fs:-5*fs])
                self.assertGreaterEqual(ratio, low)
                self.assertLessEqual(ratio, high)

    def test_filter_preserves_shape_and_input(self):
        x, _ = synthetic_ecg()
        old = x.copy()
        y = filter_signal(x, 250)
        self.assertEqual(y.shape, x.shape)
        np.testing.assert_array_equal(x, old)

    def test_r_peaks_multiple_sampling_rates_and_polarities(self):
        for fs in (250, 500):
            for polarity in (1, -1):
                with self.subTest(fs=fs, polarity=polarity):
                    x, expected = synthetic_ecg(fs, polarity)
                    detected = detect_events(filter_signal(x, fs), fs)
                    np.testing.assert_allclose(detected, expected, atol=0.012, rtol=0)

    def test_rr_calculation(self):
        result = extract_features(np.zeros(1500), [1.0, 1.8, 2.7, 3.8], 250)
        self.assertAlmostEqual(result["sdnn_ms"], 152.75252316519465, places=7)
        self.assertAlmostEqual(result["rmssd_ms"], 158.11388300841898, places=7)
        self.assertEqual(result["rr_interval_count"], 3)

    def test_r_peak_near_recording_boundary(self):
        fs = 500
        t = np.arange(20 * fs) / fs
        expected = 0.12 + np.arange(20)
        x = sum(np.exp(-((t - peak) / 0.018) ** 2) for peak in expected)
        detected = detect_events(filter_signal(x, fs), fs)
        np.testing.assert_allclose(detected, expected, atol=0.012, rtol=0)

    def test_constant_signal(self):
        result = process_biosignal([0.0] * 500, 250)
        self.assertEqual(result["detected_events"], [])
        self.assertIsNone(result["calculated_features"]["sdnn_ms"])
        self.assertIsNone(result["calculated_features"]["rmssd_ms"])

    def test_invalid_input(self):
        for data, fs in (([0.0] * 500, 100), ([0.0] * 20, 250), ([float('nan')] * 500, 250), ([1e100] * 500, 250)):
            with self.subTest(fs=fs):
                with self.assertRaises(ValueError):
                    process_biosignal(data, fs)

    def test_reference_recording(self):
        self._check_reference_recording(DATA, 500, 95)

    def test_mitbih_reference_recording(self):
        self._check_reference_recording(DATA / "mitbih_100", 360, 371)

    def test_biphasic_qrs_consistent_polarity(self):
        fs = 500
        t = np.arange(30 * fs) / fs
        expected = np.arange(1.0, 29.0, 0.8)
        x = np.zeros_like(t)
        for idx, peak in enumerate(expected):
            r_amp = 1.02 if idx % 2 == 0 else 0.98
            s_amp = -0.98 if idx % 2 == 0 else -1.02
            x += r_amp * np.exp(-((t - peak) / 0.010) ** 2)
            x += s_amp * np.exp(-((t - (peak + 0.035)) / 0.010) ** 2)
        result = process_biosignal(x.tolist(), fs)
        self.assertEqual(result["calculated_features"]["r_peak_count"], len(expected))
        self.assertLess(result["calculated_features"]["sdnn_ms"], 2.0)
        self.assertLess(result["calculated_features"]["rmssd_ms"], 2.0)

    def test_filter_custom_kwargs(self):
        x, _ = synthetic_ecg(250)
        y_default = filter_signal(x, 250)
        y_narrow = filter_signal(x, 250, low_cutoff_hz=1.0, high_cutoff_hz=30.0, filter_order=2)
        self.assertFalse(np.allclose(y_default, y_narrow))
        with self.assertRaises(ValueError):
            filter_signal(x, 250, low_cutoff_hz=40.0, high_cutoff_hz=20.0)

    def _check_reference_recording(self, directory, fs, expected_count):
        signal = np.loadtxt(directory / "raw_signal.txt")
        reference = np.loadtxt(directory / "reference_events.txt")
        detected = np.array(process_biosignal(signal.tolist(), fs)["detected_events"])
        self.assertEqual(len(reference), expected_count)
        self.assertEqual(len(detected), expected_count)
        np.testing.assert_allclose(detected, reference, atol=0.05, rtol=0)


if __name__ == "__main__":
    unittest.main()
