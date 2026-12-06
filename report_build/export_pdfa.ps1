# 把 docx 导出为 PDF/A-1（PDF 1.4，无对象流），便于逐页检查。用法: powershell -File export_pdfa.ps1 <in.docx> <out.pdf>
param([string]$In, [string]$Pdf)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($In, $false, $true)
    # ExportAsFixedFormat(path, format=PDF, open=false, optimize=print, range=all, from, to, item=content, docprops, keepIRM, bookmarks=none, structTags=false, bitmapMissingFonts=true, PDF/A=true)
    $doc.ExportAsFixedFormat($Pdf, 17, $false, 0, 0, 1, 1, 0, $false, $true, 0, $false, $true, $true)
    $doc.Close(0)
    "exported"
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
