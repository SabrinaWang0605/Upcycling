# 重跑合併題的全部分析。用法（在任何位置都可以）：
#   powershell -ExecutionPolicy Bypass -File 程式\run_all.ps1
#   powershell -ExecutionPolicy Bypass -File 程式\run_all.ps1 -Out <另一個輸出資料夾> -Fig <另一個圖表資料夾>
# 資料根目錄是本資料夾的上一層。輸出與圖表含由聯徵非公開資料算出的數字。
# 沒有聯徵非公開檔案時，需要違約率的程式會回報 FAILED，其餘照常執行。
# 圖表最後產生，讀取本次的分析輸出；重算的數字和輸出不一致時，figures.py 會停止並回報 FAILED。
param([string]$Out = (Join-Path $PSScriptRoot "輸出"),
      [string]$Fig = (Join-Path $PSScriptRoot "圖表"))

$here = $PSScriptRoot
$root = Split-Path $here -Parent
New-Item -ItemType Directory -Force -Path $Out, $Fig | Out-Null
Push-Location $root

$jobs = @(
    @("desc.py",       @(".", "$Out\desc.txt")),
    @("topicA.py",     @(".", "$Out\topicA.txt")),
    @("topicB.py",     @(".", "$Out\topicB.txt")),
    @("ci.py",         @(".", "$Out\ci.txt")),
    @("base.py",       @(".", "$Out\base.txt")),
    @("window.py",     @(".", "$Out\window.txt")),
    @("later.py",      @(".", "$Out\later.txt")),
    @("ctrl18.py",     @(".", "$Out\ctrl18.txt")),
    @("pretrend.py",   @(".", "$Out\pretrend.txt", "2019")),
    @("pretrend.py",   @(".", "$Out\pretrend_b2017.txt", "2017")),
    @("ctrl_trend.py", @(".", "$Out\ctrl_trend.txt")),
    @("trendadj.py",   @(".", "$Out\trendadj.txt")),
    @("layer3.py",     @(".", "$Out\layer3.txt")),
    @("threshold.py",  @(".", "$Out\threshold.txt")),
    @("export_loo.py",        @(".", "$Out\export_loo.txt")),
    @("vasicek_hb.py",        @(".", "$Out\vasicek_hb.txt")),
    @("vasicek_hb_export.py", @(".", "$Out\vasicek_hb_export.txt")),
    @("輔助\io_names.py",  @("經濟部指數\f110c23.xml", "經濟部指數\f110c16.xml", "$Out\io_names.txt")),
    @("輔助\reg_names.py", @("公司登記家數及實收資本額異動─按行業別分", "$Out\reg_names.txt")),
    @("figures.py",    @(".", $Fig, $Out))
)

$failed = @()
foreach ($j in $jobs) {
    $script = Join-Path $here $j[0]
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & python $script @($j[1])
    $ok = ($LASTEXITCODE -eq 0)
    $txt = $j[1] | Where-Object { $_ -like "*.txt" }
    $txt = if ($txt) { Split-Path $txt -Leaf } else { "(圖表)" }
    "{0,-22} {1,-24} {2,6:N0} s  {3}" -f $j[0], $txt, $sw.Elapsed.TotalSeconds, $(if ($ok) { "OK" } else { "FAILED" })
    if (-not $ok) { $failed += $j[0] }
}
Pop-Location
if ($failed.Count -gt 0) { "Failed: " + ($failed -join ", "); exit 1 }
