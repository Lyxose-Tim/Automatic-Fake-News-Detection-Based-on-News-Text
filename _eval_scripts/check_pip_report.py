# -*- coding: utf-8 -*-
"""比较 pip --dry-run --report 的 JSON 与目标环境已装包，列出新装 / 升级 / 降级。
用法: <target_python> -I check_pip_report.py <report.json>
（必须用目标环境的 python 运行，才能读到它的已装包）
"""
import sys, json
import importlib.metadata as md

rep = json.load(open(sys.argv[1], encoding="utf-8"))
installed = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in md.distributions()}
new, changed = [], []
for it in rep.get("install", []):
    name = it["metadata"]["name"].lower().replace("_", "-")
    ver = it["metadata"]["version"]
    if name in installed:
        changed.append(f"{name}: {installed[name]} -> {ver}")
    else:
        new.append(f"{name}=={ver}")
print("NEW:", len(new))
for x in new:
    print("  +", x)
print("CHANGED (upgrade/downgrade/reinstall of existing):", len(changed))
for x in changed:
    print("  !", x)
