import unittest
from pathlib import Path
from fastapi.testclient import TestClient

from app import app, parse_signal
from config import MAX_UPLOAD_BYTES, MAX_MULTIPART_OVERHEAD_BYTES

DATA = Path(__file__).resolve().parents[1] / "test_data"


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def post(self, name, data, **params):
        return self.client.post("/analyze", files={"file": (name, data, "text/plain")}, params=params)

    def test_real_ecg(self):
        response = self.post("raw_signal.txt", (DATA / "raw_signal.txt").read_bytes(), fs=500)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["raw_signal"]), 30000)
        self.assertEqual(len(result["filtered_signal"]), 30000)
        self.assertEqual(len(result["detected_events"]), 95)
        self.assertAlmostEqual(result["calculated_features"]["sdnn_ms"], 4.092948889351466, places=5)
        self.assertAlmostEqual(result["calculated_features"]["rmssd_ms"], 4.756433108325604, places=5)

    def test_csv_with_header_and_channel_selection(self):
        payload = "index;ecg\n" + "\n".join(f"{i};0" for i in range(500))
        response = self.post("signal.csv", payload.encode(), column=1, header=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["calculated_features"]["r_peak_count"], 0)

    def test_file_validation(self):
        for name, payload in (("signal.exe", b"1\n2"), ("signal.txt", b""), ("signal.csv", b"1,2\n3"), ("signal.txt", b"NaN\n"), ("signal.txt", b"2\n3")):
            with self.subTest(name=name, payload=payload):
                r = self.post(name, payload)
                self.assertEqual(r.status_code, 400)
                self.assertEqual(r.json()["status"], "error")

    def test_frequency_validation(self):
        for fs in (0, 100, 2001, "nan", "inf"):
            with self.subTest(fs=fs):
                r = self.post("signal.txt", b"1\n2", fs=fs)
                self.assertEqual(r.status_code, 422)
                self.assertEqual(r.json()["status"], "error")

    def test_missing_file(self):
        r = self.client.post("/analyze")
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["status"], "error")

    def test_request_limit(self):
        r = self.client.post("/analyze", headers={"Content-Length": str(MAX_UPLOAD_BYTES+MAX_MULTIPART_OVERHEAD_BYTES+1)})
        self.assertEqual(r.status_code, 413)

    def test_swagger_and_openapi(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "success"})
        self.assertEqual(self.client.get("/docs").status_code, 200)
        spec = self.client.get("/openapi.json").json()
        self.assertIn("multipart/form-data", spec["paths"]["/analyze"]["post"]["requestBody"]["content"])

    def test_parse_signal_rejects_negative_column(self):
        with self.assertRaises(ValueError):
            parse_signal("signal.csv", b"1,2\n3,4\n", column=-1, header=False)


if __name__ == "__main__":
    unittest.main()
