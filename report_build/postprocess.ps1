# 用 Word 对 pandoc 生成的 docx 做版式后处理，并导出 PDF。
# 用法: powershell -File postprocess.ps1 <in.docx> <out.docx> <out.pdf>
param([string]$In, [string]$Out, [string]$Pdf)
$ErrorActionPreference = "Stop"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($In)
    function Get-Sty($name) { try { return $doc.Styles.Item($name) } catch { return $null } }
    function Set-Body($s, $size, $indent) {
        if ($null -eq $s) { return }
        $s.Font.Name = "Times New Roman"; $s.Font.NameFarEast = "宋体"; $s.Font.Size = $size
        $s.Font.Italic = 0; $s.Font.Color = -16777216
        $pf = $s.ParagraphFormat
        $pf.LineSpacingRule = 5; $pf.LineSpacing = $word.LinesToPoints(1.25)
        $pf.SpaceBefore = 0; $pf.SpaceAfter = 3
        if ($indent) { $pf.CharacterUnitFirstLineIndent = 2 } else { $pf.CharacterUnitFirstLineIndent = 0; $pf.FirstLineIndent = 0 }
        $pf.Alignment = 3
    }
    Set-Body (Get-Sty "Body Text") 12 $true
    Set-Body (Get-Sty "First Paragraph") 12 $true
    $c = Get-Sty "Compact"
    if ($c) { Set-Body $c 10 $false; $c.ParagraphFormat.Alignment = 0; $c.ParagraphFormat.LineSpacingRule = 0; $c.ParagraphFormat.SpaceAfter = 0; $c.ParagraphFormat.DisableLineHeightGrid = -1 }
    foreach ($h in @(@("Heading 1", 15), @("Heading 2", 13), @("Heading 3", 12))) {
        $s = Get-Sty $h[0]
        if ($s) { $s.Font.Name = "Times New Roman"; $s.Font.NameFarEast = "黑体"; $s.Font.Size = $h[1]; $s.Font.Bold = 1; $s.Font.Color = -16777216
                  $s.ParagraphFormat.SpaceBefore = 12; $s.ParagraphFormat.SpaceAfter = 6; $s.ParagraphFormat.KeepWithNext = -1 }
    }
    foreach ($n in @("Image Caption", "Table Caption")) {
        $s = Get-Sty $n
        if ($s) { $s.Font.Name = "Times New Roman"; $s.Font.NameFarEast = "宋体"; $s.Font.Size = 10.5; $s.Font.Italic = 0; $s.Font.Bold = 1; $s.Font.Color = -16777216
                  $s.ParagraphFormat.Alignment = 1; $s.ParagraphFormat.CharacterUnitFirstLineIndent = 0; $s.ParagraphFormat.FirstLineIndent = 0
                  $s.ParagraphFormat.SpaceBefore = 3; $s.ParagraphFormat.SpaceAfter = 6 }
    }
    $tc = Get-Sty "Table Caption"; if ($tc) { $tc.ParagraphFormat.KeepWithNext = -1 }
    foreach ($n in @("Captioned Figure", "Figure")) {
        $s = Get-Sty $n
        if ($s) { $s.ParagraphFormat.Alignment = 1; $s.ParagraphFormat.KeepWithNext = -1; $s.ParagraphFormat.CharacterUnitFirstLineIndent = 0; $s.ParagraphFormat.FirstLineIndent = 0 }
    }
    $sc = Get-Sty "Source Code"
    if ($sc) { $sc.Font.Name = "Consolas"; $sc.Font.NameFarEast = "宋体"; $sc.Font.Size = 7.5; $sc.ParagraphFormat.LineSpacingRule = 0; $sc.ParagraphFormat.SpaceAfter = 0; $sc.ParagraphFormat.SpaceBefore = 0; $sc.ParagraphFormat.DisableLineHeightGrid = -1 }
    $vc = Get-Sty "Verbatim Char"; if ($vc) { $vc.Font.Name = "Consolas"; $vc.Font.Size = 7.5 }
    $bib = Get-Sty "Bibliography"
    if ($bib) { Set-Body $bib 10.5 $false; $bib.ParagraphFormat.LeftIndent = 21; $bib.ParagraphFormat.FirstLineIndent = -21; $bib.ParagraphFormat.Alignment = 0 }
    $t = Get-Sty "ReportTitle"
    if ($t) { $t.Font.Name = "Times New Roman"; $t.Font.NameFarEast = "黑体"; $t.Font.Size = 18; $t.Font.Bold = 1; $t.Font.Color = -16777216
              $t.ParagraphFormat.Alignment = 1; $t.ParagraphFormat.SpaceBefore = 12; $t.ParagraphFormat.SpaceAfter = 12; $t.ParagraphFormat.FirstLineIndent = 0 }
    $a = Get-Sty "ReportAuthor"
    if ($a) { $a.Font.Name = "Times New Roman"; $a.Font.NameFarEast = "宋体"; $a.Font.Size = 12; $a.Font.Color = -16777216
              $a.ParagraphFormat.Alignment = 1; $a.ParagraphFormat.SpaceAfter = 12; $a.ParagraphFormat.FirstLineIndent = 0 }

    # 三线表：上下 1.5 磅、表头下 0.75 磅、无竖线；表格居中、按窗口自适应、表头跨页重复
    foreach ($tb in $doc.Tables) {
        $tb.Rows.Alignment = 1
        $pf = $tb.Range.ParagraphFormat
        $pf.CharacterUnitFirstLineIndent = 0; $pf.CharacterUnitLeftIndent = 0; $pf.FirstLineIndent = 0; $pf.LeftIndent = 0
        $pf.Alignment = 0; $pf.LineSpacingRule = 0; $pf.SpaceAfter = 0; $pf.SpaceBefore = 0
        $tb.AutoFitBehavior(1)
        $tb.AutoFitBehavior(2)
        $tb.Borders.Enable = 0
        foreach ($k in @(-1, -3)) { $b = $tb.Borders.Item($k); $b.LineStyle = 1; $b.LineWidth = 12 }
        $hb = $tb.Rows.Item(1).Borders.Item(-3); $hb.LineStyle = 1; $hb.LineWidth = 6
        $tb.Rows.Item(1).HeadingFormat = -1
        $tb.Rows.Item(1).Range.Font.Bold = 1
        $tb.TopPadding = 1; $tb.BottomPadding = 1
        $tb.Range.ParagraphFormat.DisableLineHeightGrid = -1
        $tb.Rows.AllowBreakAcrossPages = 0
        # 表前的题注（及其间可能的空段落）与表格保持在同一页
        $prev = $tb.Range.Previous(4, 1)
        for ($q = 0; $q -lt 2 -and $null -ne $prev; $q++) {
            $prev.ParagraphFormat.KeepWithNext = -1
            if ($prev.Text.Trim().Length -gt 0) { break }
            $prev = $prev.Previous(4, 1)
        }
        $nr = $tb.Rows.Count
        if ($nr -le 15) { for ($r = 1; $r -lt $nr; $r++) { $tb.Rows.Item($r).Range.ParagraphFormat.KeepWithNext = -1 } }
        else { $tb.Rows.Item(1).Range.ParagraphFormat.KeepWithNext = -1 }
        # 长文字表指定列宽（百分比），按表头第一格识别
        $h1 = $tb.Cell(1, 1).Range.Text -replace "[\r\a\s]", ""
        $widths = @{ "#" = @(7, 83, 10); "编号" = @(12, 88); "行号" = @(9, 14, 11, 5, 47, 14); "脚本" = @(38, 47, 15); "规划项" = @(26, 52, 22); "项目" = @(24, 18, 58) }
        if ($widths.ContainsKey($h1) -and $tb.Columns.Count -eq $widths[$h1].Count) {
            $tb.AllowAutoFit = $false
            $tb.PreferredWidthType = 2; $tb.PreferredWidth = 100
            for ($ci = 1; $ci -le $tb.Columns.Count; $ci++) { $col = $tb.Columns.Item($ci); $col.PreferredWidthType = 2; $col.PreferredWidth = $widths[$h1][$ci - 1] }
        }
    }
    # 代码章与附录另起一页
    foreach ($p in $doc.Paragraphs) {
        $sn = $p.Style.NameLocal
        if ($sn -eq "Image Caption" -or $sn -eq "Table Caption" -or $sn -eq "Captioned Figure" -or $sn -eq "Figure") {
            $p.Format.CharacterUnitFirstLineIndent = 0; $p.Format.CharacterUnitLeftIndent = 0
            $p.Format.FirstLineIndent = 0; $p.Format.LeftIndent = 0; $p.Format.Alignment = 1
            if ($sn -eq "Table Caption") { $p.Format.KeepWithNext = -1; $p.Format.KeepTogether = -1 }
            continue
        }
        if ($sn -eq "Bibliography") { $p.Range.Font.Name = "Times New Roman"; $p.Range.Font.NameFarEast = "宋体"; $p.Range.Font.Size = 10.5; $p.Format.DisableLineHeightGrid = -1; continue }
        if ($sn -match "Heading 1|标题 1") {
            $txt = $p.Range.Text.Trim()
            if ($txt -eq "7 实验代码" -or $txt -eq "附录" -or $txt -eq "6 参考文献") { $p.Format.PageBreakBefore = -1 }
        }
    }
    # 页眉
    $hdr = $doc.Sections.Item(1).Headers.Item(1).Range
    $hdr.Text = "基于新闻文本的真假新闻自动识别——兼论捷径学习与跨来源稳健性"
    $hdr.Font.Size = 9; $hdr.ParagraphFormat.Alignment = 1
    $doc.Repaginate()
    # 各章起始页
    $marks = @()
    foreach ($p in $doc.Paragraphs) {
        if ($p.Style.NameLocal -match "Heading 1|标题 1") { $marks += ("{0}`t{1}" -f $p.Range.Information(3), $p.Range.Text.Trim()) }
    }
    $total = $doc.ComputeStatistics(2)
    $doc.SaveAs2($Out, 12)
    $doc.ExportAsFixedFormat($Pdf, 17)
    $doc.Close(0)
    "pages total: $total"
    $marks
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
