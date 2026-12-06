# -*- coding: utf-8 -*-
"""F5：从 F1 / F3 结果表计算 RESULTS 第 10 节引用的差值，写 outputs/final/f_key_numbers.csv（不训练、不读测试文本）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

import config
import common
import final_lib as fl

F = lambda n: common.read_csv(fl.FINAL_DIR / f"{n}.csv")
T = lambda n: common.read_csv(config.TABLE_DIR / f"{n}.csv")


def main():
    c = F("f3_confirm")
    m = c[c.seed == "mean"].set_index(["model", "test_text"])["accuracy"].astype(float)
    ft = T("final_test").set_index("name")["accuracy"].astype(float)
    s = F("f1_candidates_summary").set_index("candidate")["accuracy_mean"].astype(float)
    p4 = T("p4_bert_cv_summary").set_index(["config", "eval_text"])["accuracy_mean"].astype(float)
    rows = [
        ("F3: STD (V0, mean of 3 seeds) - FINAL_LR (test)", m[("STD", "V0")] - ft["FINAL_LR"], "f3_confirm, final_test"),
        ("F3: STD on V0 - STD on V4 (test, means)", m[("STD", "V0")] - m[("STD", "V4")], "f3_confirm"),
        ("F3: ROBUST on V4 - FINAL_LR on V4 test", m[("ROBUST", "V4")] - ft["FINAL_LR_on_V4_test"], "f3_confirm, final_test"),
        ("F3: ROBUST on V4 - DESHORTCUT_LR_V4 (test)", m[("ROBUST", "V4")] - ft["DESHORTCUT_LR_V4"], "f3_confirm, final_test"),
        ("F3: ROBUST on V4 - STD on V4 (test, means)", m[("ROBUST", "V4")] - m[("STD", "V4")], "f3_confirm"),
        ("F3: STD on V0 - ROBUST on V0 (test, means)", m[("STD", "V0")] - m[("ROBUST", "V0")], "f3_confirm"),
        ("F1: C1 CV - FINAL_LR CV (L2|C=10)", s["C1"] - T("e5_path_summary").set_index("config").loc["L2|C=10", "accuracy_mean"],
         "f1_candidates_summary, e5_path_summary"),
        ("F1/P4: T4cv (ROBUST recipe, CV on V4) - LR same:V4 (CV)", p4[("T4cv", "V4")] - T("e6_summary").set_index("config").loc["same:V4", "accuracy_mean"],
         "p4_bert_cv_summary, e6_summary"),
    ]
    out = pd.DataFrame(rows, columns=["name", "value", "source_tables"])
    out["value"] = out["value"].astype(float).round(4)
    fl.fsave(out, "f_key_numbers")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
