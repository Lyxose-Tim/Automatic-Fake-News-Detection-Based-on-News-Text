# Z 阶段 GPU 任务队列（顺序执行；任一步失败即停止）。用法: powershell -File outputs\plan_fill\run_gpu_queue.ps1 <CUMCM python.exe>
param([string]$Py)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$steps = @(
  @("z1train", "--model", "std"), @("z1train", "--model", "detector"),
  @("z1ig", "--model", "std"), @("z1ig", "--model", "detector"),
  @("z3cv", "--model", "std", "--fold", "0"), @("z3cv", "--model", "std", "--fold", "1"), @("z3cv", "--model", "std", "--fold", "2"),
  @("z3cv", "--model", "std", "--fold", "3"), @("z3cv", "--model", "std", "--fold", "4"),
  @("z3cv", "--model", "detector", "--fold", "0"), @("z3cv", "--model", "detector", "--fold", "1"), @("z3cv", "--model", "detector", "--fold", "2"),
  @("z3cv", "--model", "detector", "--fold", "3"), @("z3cv", "--model", "detector", "--fold", "4"),
  @("z1shap")
)
foreach ($s in $steps) {
  $t = Get-Date
  "=== START $($s -join ' ')  $($t.ToString('s'))"
  & $Py -I src\s31_plan_fill_bert.py --job @s 2>&1 | Where-Object { $_ -notmatch "Loading weights|it/s\]" } | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { "=== FAILED $($s -join ' ') exit $LASTEXITCODE"; exit 1 }
  "=== DONE $($s -join ' ')  $([int]((Get-Date) - $t).TotalSeconds) s"
}
"=== ALL DONE"
