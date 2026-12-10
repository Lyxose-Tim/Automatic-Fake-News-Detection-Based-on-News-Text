"""列出文档中仍以"裸原代号"出现的旧实验编号（见 实验编号对照.md）。

用法：python -I _eval_scripts/check_old_codes.py [输出文件]
- 旧编号：F1、F3、O1–O4、X1、X1b、X2、Y1、Z1–Z6（已改为 P14–P29）。
- 以"原 X1"形式出现的注释、反引号内的文件名/表名、流程步骤代号（F0、F2、F4、F5、X3、Y2、Z0、R1）不算残留。
- 另列出未加"审计"前缀的审计条目号（P0-1、P1-8 这类带连字符的写法）。
退出码：有残留时为 1。
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["RESULTS.md", "README.md", "README_run.md", "deliver/model_card.md", "outputs/figures/FIGURES_v3.md", "实验编号对照.md"]
OLD = re.compile(r"(?<![A-Za-z0-9_`-])(F1|F3|O[1-4]|X1b|X1|X2|Y1|Z[1-6])(?![A-Za-z0-9_])")
AUDIT = re.compile(r"(?<![A-Za-z0-9_])P[0-2]-\d{1,2}(?![0-9])")
SCHEME = re.compile(r"(?<![A-Za-z0-9_`])P[1-7] (STD|ROB|QN|MIX)")


def strip_code(line: str) -> str:
    return re.sub(r"`[^`]*`", "", line)


def main() -> int:
    out_lines = []
    n = 0
    for rel in DOCS:
        p = ROOT / rel
        if not p.exists():
            continue
        in_map = rel == "实验编号对照.md"
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            s = strip_code(line)
            hits = []
            if not in_map:
                for m in OLD.finditer(s):
                    before = s[max(0, m.start() - 2):m.start()]
                    if before.endswith("原 ") or before.endswith("原"):
                        continue
                    # 区间写法"原 O1–O4"中的第二个代号
                    if re.search(r"原 ?[A-Z]\d[–、-]$", s[max(0, m.start() - 6):m.start()]):
                        continue
                    hits.append(m.group(0))
                for m in SCHEME.finditer(s):
                    hits.append("方案:" + m.group(0))
            for m in AUDIT.finditer(s):
                if not s[max(0, m.start() - 3):m.start()].endswith("审计 ") and not s[max(0, m.start() - 2):m.start()].endswith("审计"):
                    hits.append("审计号:" + m.group(0))
            if hits:
                n += len(hits)
                out_lines.append(f"{rel}:{i}: {sorted(set(hits))} | {line.strip()[:160]}")
    text = "\n".join(out_lines) + f"\n合计 {n} 处\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text, encoding="utf-8")
    else:
        sys.stdout.buffer.write(text.encode("utf-8"))
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main())
