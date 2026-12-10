# 报告完整构建：图 → 报告正文.md → 数字核对 → pandoc（模板样式）→ 公式编号、题注样式与表格列宽 → Word 后处理 → docx + PDF → 逐页 PNG
# 用法（任意目录）: powershell -File <仓库>\report_build\build_all.ps1 [-NoCode]
#   文稿目录默认是仓库的上一级目录（可用环境变量 REPORT_DOC_DIR 指定），其中需要有 实验报告模板.docx；
#   生成的 报告正文.md、报告初稿.docx 写到文稿目录，PDF 写到 report_build\。
#   python 解释器取环境变量 FAKE_NEWS_BASE_PY，未设置时用 PATH 中的 python（base 环境：pandas、matplotlib、PIL）。
#   -NoCode：不生成第 7 章（代码全文），正文中指向第 7 章的引用改为指向代码仓库。
param([switch]$NoCode)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$doc = if ($env:REPORT_DOC_DIR) { $env:REPORT_DOC_DIR } else { Split-Path -Parent $repo }
$py = if ($env:FAKE_NEWS_BASE_PY) { $env:FAKE_NEWS_BASE_PY } else { "python" }
$rb = Join-Path $repo "report_build"
Set-Location $doc
& $py -I "$rb\make_figs.py"
if ($NoCode) { & $py -I "$rb\build_report.py" --no-code | Select-Object -First 1 } else { & $py -I "$rb\build_report.py" | Select-Object -First 1 }
& $py -I "$rb\check_report_numbers.py" 报告正文.md $repo
pandoc 报告正文.md -f markdown -t docx --reference-doc 实验报告模板.docx --resource-path=. -o "$rb\pandoc_raw.docx"
& $py -I "$rb\number_equations.py" "$rb\pandoc_raw.docx"
& $py -I "$rb\format_docx.py" "$rb\pandoc_raw.docx"
powershell -NoProfile -ExecutionPolicy Bypass -File "$rb\postprocess.ps1" "$rb\pandoc_raw.docx" "$doc\报告初稿.docx" "$rb\报告初稿.pdf"
# 逐页渲染为 PNG（每 4 页拼一张总览），用于人工检查版式
$pages = Join-Path $rb "pages"
if (Test-Path $pages) { Remove-Item "$pages\*" -Force }
powershell -NoProfile -ExecutionPolicy Bypass -File "$rb\render_pages.ps1" "$rb\报告初稿.pdf" $pages 900
& $py -I -c "
import sys,glob
from PIL import Image
d=sys.argv[1]; fs=sorted(glob.glob(d+'/p*.png'))
for k in range(0,len(fs),4):
    ims=[Image.open(f) for f in fs[k:k+4]]
    w,h=ims[0].size; S=Image.new('RGB',(2*w+10,2*h+10),'grey')
    for i,im in enumerate(ims): S.paste(im,((i%2)*(w+10),(i//2)*(h+10)))
    S.save(f'{d}/sheet_{k//4+1:02d}.png')
" $pages
