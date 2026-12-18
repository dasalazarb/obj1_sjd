"""Synthetic in-memory checks; no clinical data or generated outputs in Git."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("explorer", ROOT/"src/block_A/13_essdai_pop_explorer.py")
explorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(explorer)


def fixture():
    sequence = pd.DataFrame([
        ("SYN-A", "E1", "2020-01-01", 1, 0.0),
        ("SYN-A", "E2", "2021-01-01", 5, 366/365.25),
        ("SYN-B", "E3", "2020-01-01", 7, 0.0),
        ("SYN-B", "E4", "2021-01-01", 2, 366/365.25),
        ("SYN-C", "E5", "2020-01-01", 2, 0.0),
    ], columns=explorer.KEYS+["clinical_anchor_date", "essdai__total", "time_since_essdai_index_years"])
    integrated = sequence[explorer.KEYS].assign(pop__status=["Pop2","Pop1","Pop1","Pop3",None],
                                                  esspri__total=[6,None,4,2,None])
    patterns = pd.DataFrame([
        ("SYN-A", 3, "worsening_observed", 2, 1, "official_baseline"),
        ("SYN-A", 5, "within_threshold_observed", 2, 1, "official_baseline"),
        ("SYN-B", 3, "improvement_observed", 2, 7, "official_baseline"),
        ("SYN-B", 5, "improvement_observed", 2, 7, "official_baseline"),
    ], columns=["patient_id","threshold_abs","observed_pattern","n_distinct_essdai_dates",
                "essdai_index_score","essdai_index_source"])
    eligibility = pd.concat([patterns, pd.DataFrame({"patient_id":["SYN-C","SYN-C"], "threshold_abs":[3,5]})])
    return integrated, patterns, eligibility, sequence


class ExplorerTest(unittest.TestCase):
    def test_preserves_patterns_and_episode_pop(self):
        payload = explorer.make_payload(*fixture())
        self.assertEqual(payload["insufficient"], 1)
        p = payload["patients"][0]
        self.assertEqual(p["patterns"]["3"], "worsening_observed")
        self.assertEqual(p["patterns"]["5"], "within_threshold_observed")
        self.assertEqual([v["pop"] for v in p["visits"]], ["Pop2","Pop1"])
        self.assertEqual([v["delta"] for v in p["visits"]], [0,4])
        self.assertIsNone(p["visits"][1]["esspri"])
        summary = explorer.summary(payload)
        row = summary[(summary.threshold_abs==3)&(summary.observed_pattern=="worsening_observed")&(summary.ever_pop=="Pop1")].iloc[0]
        self.assertEqual((row.patients,row.selected_dates,row.dates_in_pop),(1,2,1))

    def test_missing_and_unmatched_episode(self):
        x,p,e,s = fixture()
        x.loc[0,"pop__status"] = None
        self.assertEqual(explorer.make_payload(x,p,e,s)["patients"][0]["visits"][0]["pop"], "Unclassifiable")
        with self.assertRaises(explorer.ContractError):
            explorer.make_payload(x.iloc[1:],p,e,s)
        with self.assertRaises(explorer.ContractError):
            explorer.make_payload(pd.concat([x,x.iloc[:1]]),p,e,s)

    def test_private_output_and_safe_json(self):
        payload = explorer.make_payload(*fixture())
        payload["patients"][0]["id"] = "</script><script>bad()</script>"
        with tempfile.TemporaryDirectory() as temp:
            paths = explorer.publish(payload,Path(temp))
            for path in paths.values():
                self.assertEqual(path.stat().st_mode & 0o777,0o600)
            html = paths["reports"].read_text()
            self.assertNotIn("<script>bad()",html)
            self.assertIn("Content-Security-Policy",html)
            self.assertNotIn("__EXPLORER_PAYLOAD__",html)


if __name__ == "__main__":
    unittest.main()
