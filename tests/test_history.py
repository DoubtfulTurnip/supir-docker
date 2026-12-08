import importlib.util
import pathlib
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "history", pathlib.Path(__file__).resolve().parent.parent / "SUPIR" / "utils" / "history.py")
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)


class PruneHistoryTest(unittest.TestCase):
    def make(self, root, ids):
        for event_id in ids:
            d = pathlib.Path(root) / event_id[:5] / event_id[5:]
            d.mkdir(parents=True)
            (d / "logs.txt").write_text("{}")

    def test_keeps_newest(self):
        with tempfile.TemporaryDirectory() as root:
            ids = [f"1700000000{i:03d}" for i in range(10)]
            self.make(root, ids)
            removed = history.prune_history(root, 4)
            left = sorted(p.parent.parent.name + p.parent.name for p in pathlib.Path(root).glob("*/*/logs.txt"))
            self.assertEqual(removed, 6)
            self.assertEqual(left, ids[-4:])

    def test_noop_when_under_limit_or_disabled(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root, ["1700000000001", "1700000000002"])
            self.assertEqual(history.prune_history(root, 5), 0)
            self.assertEqual(history.prune_history(root, 0), 0)
            self.assertEqual(len(list(pathlib.Path(root).glob("*/*/logs.txt"))), 2)

    def test_missing_dir(self):
        self.assertEqual(history.prune_history("/nonexistent/path", 3), 0)


if __name__ == "__main__":
    unittest.main()
