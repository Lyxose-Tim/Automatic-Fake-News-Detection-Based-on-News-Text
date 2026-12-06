# -*- coding: utf-8 -*-
"""汇总辅助：从已有结果表计算 RESULTS.md 引用的差值类数字，写入 outputs/tables/key_numbers.csv（不训练、不读测试文本）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

import config
import common

T = lambda f: common.read_csv(config.TABLE_DIR / f)


def main():
    e2 = T("e2_summary.csv").set_index("config")["accuracy_mean"]
    e6 = T("e6_summary.csv").set_index("config")["accuracy_mean"]
    ft = T("final_test.csv").set_index("name")["accuracy"]
    e10 = T("e10_summary.csv").set_index("setting")["accuracy_mean"]
    cnn = T("final_test_textcnn.csv")
    cnn_mean = float(cnn.loc[cnn.seed.astype(str) == "mean", "accuracy"].iloc[0])
    e5 = T("e5_path_summary.csv").set_index("config")
    lc = T("e5_learning_curve.csv").set_index("frac")["accuracy_mean"]
    rows = [
        ("E2: L2a - L2c (duplicates + plain KFold)", e2["L2a_dev+dups_plainKFold"] - e2["L2c_dev_groupKFold"], "e2_summary"),
        ("E2: L2b - L2c (plain KFold, deduplicated)", e2["L2b_dev_plainKFold"] - e2["L2c_dev_groupKFold"], "e2_summary"),
        ("E6: V0 - V4 (same-variant CV)", e6["same:V0"] - e6["same:V4"], "e6_summary"),
        ("E6: V0 - transfer V0->V4 (CV)", e6["same:V0"] - e6["transfer:V0->V4"], "e6_summary"),
        ("E6: V0 - truncate:50 (CV)", e6["same:V0"] - e6["truncate:50"], "e6_summary"),
        ("E5: L2 val acc C=10 - C=0.01", e5.loc["L2|C=10", "accuracy_mean"] - e5.loc["L2|C=0.01", "accuracy_mean"], "e5_path_summary"),
        ("E5: L1 C=100 - L2 C=10 (val acc)", e5.loc["L1|C=100", "accuracy_mean"] - e5.loc["L2|C=10", "accuracy_mean"], "e5_path_summary"),
        ("E5: learning curve 100% - 80%", lc[1.0] - lc[0.8], "e5_learning_curve"),
        ("E5: learning curve 100% - 10%", lc[1.0] - lc[0.1], "e5_learning_curve"),
        ("E7: FINAL_LR (V0 test) - FINAL_LR on V4 test", ft["FINAL_LR"] - ft["FINAL_LR_on_V4_test"], "final_test"),
        ("E7: FINAL_LR - DESHORTCUT_LR_V4", ft["FINAL_LR"] - ft["DESHORTCUT_LR_V4"], "final_test"),
        ("E7: E3_PassiveAggressive - FINAL_LR", ft["E3_PassiveAggressive"] - ft["FINAL_LR"], "final_test"),
        ("E9: TextCNN mean - FINAL_LR (test)", cnn_mean - ft["FINAL_LR"], "final_test_textcnn, final_test"),
        ("E10: T1 mean - FINAL_LR (test)", e10["T1"] - ft["FINAL_LR"], "e10_summary, final_test"),
        ("E10: T3 mean - T1 mean (test)", e10["T3"] - e10["T1"], "e10_summary"),
        ("E10: T1 mean - T1->V4 test mean", e10["T1"] - e10["T1->V4 test"], "e10_summary"),
        ("E10: T2 mean - DESHORTCUT_LR_V4 (both V4 train/test)", e10["T2"] - ft["DESHORTCUT_LR_V4"], "e10_summary, final_test"),
        ("E10: T1->V4 test mean - FINAL_LR on V4 test", e10["T1->V4 test"] - ft["FINAL_LR_on_V4_test"], "e10_summary, final_test"),
    ]
    out = pd.DataFrame(rows, columns=["name", "value", "source_tables"])
    out["value"] = out["value"].round(4)
    common.save_table(out, "key_numbers")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
