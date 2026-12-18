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
    integrated = sequence[explorer.KEYS+["clinical_anchor_date","essdai__total"]].assign(
        pop__status=["Pop2","Pop1","Pop1","Pop3",None], esspri__total=[6,None,4,2,None],
        clinical_baseline_date="2020-01-01", is_clinical_baseline=[True,False,True,False,True])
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


    def test_esspri_independent_eligibility_dates_and_groups(self):
        x,p,e,s = fixture()
        # C: no eligible ESSDAI trajectory, but two later ESSPRI dates.
        extra = pd.DataFrame([
            ("SYN-C","E6","2019-12-01",1,10,"Pop2"),
            ("SYN-C","E7","2020-01-01",2,10,"Pop2"),  # nonofficial baseline companion
            ("SYN-C","E8","2020-02-01",None,2,None),
            ("SYN-C","E9","2021-02-01",None,6,"Unclassifiable"),
            ("SYN-C","E10","2021-02-01",None,3,"Unclassifiable"),
            ("SYN-C","E11","2022-02-01",None,7,"Unclassifiable"),
        ],columns=explorer.KEYS+["clinical_anchor_date","essdai__total","esspri__total","pop__status"])
        extra = extra.assign(clinical_baseline_date="2020-01-01",is_clinical_baseline=False)
        payload = explorer.make_payload(pd.concat([x,extra]),p,e,s)
        self.assertEqual([r["id"] for r in payload["patients"]],["SYN-A","SYN-B"])
        pri = payload["esspri"]
        self.assertEqual(pri["total"],3)
        self.assertEqual(pri["insufficient"],1)  # A has only one valid ESSPRI
        self.assertEqual(pri["discordant_followup_dates"],1)
        c = next(r for r in pri["patients"] if r["id"]=="SYN-C")
        self.assertEqual(c["index_source"],"first_observed_after_official_baseline")
        self.assertEqual([v["episode"] for v in c["visits"]],["E8","E9","E11"])
        self.assertEqual([v["delta"] for v in c["visits"]],[0,4,5])
        self.assertEqual(c["visits"][0]["t"],0)
        self.assertIsNone(c["visits"][0]["essdai"])
        self.assertEqual(c["visits"][0]["pop"],"Unclassifiable")
        self.assertEqual(c["patterns"],{"3":"worsening_observed","5":"worsening_observed"})
        b = next(r for r in pri["patients"] if r["id"]=="SYN-B")
        self.assertEqual(b["index_source"],"official_baseline")
        self.assertEqual(b["patterns"]["3"],"within_threshold_observed")

    def test_esspri_thresholds_and_reversions(self):
        classify = explorer.esspri_pattern
        self.assertEqual(classify([1,5],3),"worsening_observed")
        self.assertEqual(classify([1,5],5),"within_threshold_observed")
        self.assertEqual(classify([8,3],5),"improvement_observed")
        self.assertEqual(classify([2,7,5],5),"intermittent_observed")
        self.assertEqual(classify([8,3,6],5),"intermittent_observed")
        self.assertEqual(classify([5,8,2],3),"intermittent_observed")
        self.assertEqual(classify([16/3,7/3],3),"improvement_observed")
        self.assertEqual(classify([0,10],5),"worsening_observed")
        self.assertEqual(classify([5,2,1],3),"improvement_observed")

    def test_invalid_esspri_and_separate_summary(self):
        x,p,e,s = fixture()
        x.loc[0,"esspri__total"] = 10.1
        with self.assertRaises(explorer.ContractError):
            explorer.make_payload(x,p,e,s)
        payload=explorer.make_payload(*fixture())
        with tempfile.TemporaryDirectory() as temp:
            paths=explorer.publish(payload,Path(temp))
            pri=pd.read_csv(paths["esspri_tables"])
            row=pri[(pri.threshold_abs==3)&(pri.observed_pattern=="within_threshold_observed")&(pri.ever_pop=="All")].iloc[0]
            self.assertEqual((row.patients,row.selected_dates),(1,2))
            self.assertEqual(paths["esspri_tables"].stat().st_mode&0o777,0o600)


if __name__ == "__main__":
    unittest.main()

