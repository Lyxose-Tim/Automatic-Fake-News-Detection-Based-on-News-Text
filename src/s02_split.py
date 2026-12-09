# -*- coding: utf-8 -*-
"""Task 2：划分（A3）。两次 StratifiedGroupKFold(5, shuffle=True, random_state=42)。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config
import common


def main():
    t0 = time.perf_counter()
    df = common.read_csv(config.DATA_DIR / "news_clean.csv")
    y, g = df["y"].to_numpy(), df["group_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
    _, test_idx = next(iter(sgkf.split(np.zeros(len(df)), y, g)))   # 第 0 折作为测试集
    is_test = np.zeros(len(df), bool)
    is_test[test_idx] = True
    dev = df[~is_test].reset_index(drop=True)
    cv_fold = np.full(len(dev), -1)
    sgkf2 = StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
    for k, (_, va) in enumerate(sgkf2.split(np.zeros(len(dev)), dev["y"].to_numpy(), dev["group_id"].to_numpy())):
        cv_fold[va] = k
    assert (cv_fold >= 0).all()

    splits = pd.concat([
        pd.DataFrame({"row_id": dev["row_id"], "split": "dev", "cv_fold": cv_fold}),
        pd.DataFrame({"row_id": df.loc[is_test, "row_id"], "split": "test", "cv_fold": -1}),
    ]).sort_values("row_id").reset_index(drop=True)

    # ---- 断言（重点防范 2）
    frac = is_test.mean()
    assert 0.185 <= frac <= 0.215, frac
    assert not set(df.loc[is_test, "group_id"]) & set(dev["group_id"]), "group leak dev/test"
    fold_groups = [set(dev.loc[cv_fold == k, "group_id"]) for k in range(config.N_FOLDS)]
    for i in range(config.N_FOLDS):
        for j in range(i + 1, config.N_FOLDS):
            assert not fold_groups[i] & fold_groups[j], f"group leak fold {i}/{j}"
    shares = {f"fold{k}": dev.loc[cv_fold == k, "y"].mean() for k in range(config.N_FOLDS)}
    shares["test"] = df.loc[is_test, "y"].mean()
    for k, v in shares.items():
        assert 0.477 <= v <= 0.537, (k, v)

    # 审计 P1-13 后新增：写盘前与冻结划分逐字节核对，不一致时不覆盖已有 splits.csv
    common.verify_frozen_split(data=splits.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    splits.to_csv(config.DATA_DIR / "splits.csv", index=False, encoding="utf-8", lineterminator="\n")
    md5 = common.file_md5(config.DATA_DIR / "splits.csv")
    (config.DATA_DIR / "splits.md5").write_text(md5 + "\n", encoding="utf-8")

    sizes = pd.DataFrame([{"part": k, "n": int((cv_fold == int(k[-1])).sum()) if k != "test" else int(is_test.sum()),
                           "fake_share": round(v, 4)} for k, v in shares.items()])
    common.save_table(sizes, "split_sizes")
    common.record_runtime("s02_split", time.perf_counter() - t0)
    print(f"test {int(is_test.sum())} ({frac:.3%})  dev {len(dev)}  fold sizes {np.bincount(cv_fold).tolist()}")
    print("fake shares:", {k: round(v, 4) for k, v in shares.items()})
    print("splits.md5:", md5)


if __name__ == "__main__":
    main()
