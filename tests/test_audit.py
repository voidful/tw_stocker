from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.audit_timestamps import inspect


class TimestampTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "0050.csv"

    def test_equal_instants_and_distinct_numeric_closes(self):
        self.path.write_text(
            "Datetime,Close\n"
            "2025-05-13 11:15:00+08:00,974\n"
            "2025-05-13 03:15:00+00:00,974.0\n"
            "2025-05-13 03:20:00+00:00,974.0\n"
            "2025-05-13 03:15:00Z,975\n"
        )
        before = self.path.read_bytes()
        row = inspect(self.path, False, True)
        self.assertEqual(row['unique_timestamps'], 2)
        self.assertEqual(row['conflicting_close'], 1)
        self.assertEqual(row['repeated_timestamps'], 1)
        self.assertEqual(row['extra_rows'], 2)
        self.assertEqual([s['line'] for s in row['conflicts']], [2, 3, 5])
        self.assertEqual(self.path.read_bytes(), before)

    def test_header_only_and_missing_prices(self):
        self.path.write_text("Date,Close\n")
        self.assertEqual(inspect(self.path, True)['records'], 0)
        self.path.write_text("Date,Close\n2025-01-02,\n2025-01-02,NaN\n2025-01-02,3.0\n2025-01-02,3")
        result = inspect(self.path, True)
        self.assertEqual(result['conflicting_close'], 0)
        self.assertEqual(result['missing_close'], 2)
        self.assertEqual(result['extra_rows'], 3)

    def test_invalid_rows_cannot_pass(self):
        for row in ('2025-05-13 03:15:00,1', 'oops,1', '2025-05-13 03:15:00Z', '2025-05-13 03:15:00Z,x'):
            self.path.write_text('Datetime,Close\n' + row)
            with self.assertRaisesRegex(ValueError, '0050.csv line 2'):
                inspect(self.path, False)
