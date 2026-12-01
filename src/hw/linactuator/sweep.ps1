# Turns a sweep CSV table into the Arduino's sweep command and copies it to the
# clipboard, ready to paste into the Serial Monitor.
#
# CSV columns: angle_deg,hold_s   (one row per step, header row required)
#
# Usage:  .\src\hw\linactuator\sweep.ps1                 (uses sweep_example.csv)
#         .\src\hw\linactuator\sweep.ps1 my_sweep.csv

param(
    [string]$CsvPath = (Join-Path $PSScriptRoot 'sweep_example.csv')
)

$MaxSteps = 40       # SWEEP_MAX_STEPS in linactuator.ino
$MaxChars = 399      # LINE_MAX - 1 in linactuator.ino

$rows = @(Import-Csv -Path $CsvPath)
if ($rows.Count -eq 0) { throw "No rows in $CsvPath" }
foreach ($col in 'angle_deg', 'hold_s') {
    if ($col -notin $rows[0].PSObject.Properties.Name) {
        throw "$CsvPath needs a header row with columns: angle_deg,hold_s"
    }
}
if ($rows.Count -gt $MaxSteps) { throw "$($rows.Count) steps; the Arduino takes at most $MaxSteps." }

$inv = [System.Globalization.CultureInfo]::InvariantCulture
$steps = for ($i = 0; $i -lt $rows.Count; $i++) {
    $angle = 0.0; $hold = 0.0
    $okA = [double]::TryParse($rows[$i].angle_deg, [System.Globalization.NumberStyles]::Float, $inv, [ref]$angle)
    $okH = [double]::TryParse($rows[$i].hold_s, [System.Globalization.NumberStyles]::Float, $inv, [ref]$hold)
    if (-not ($okA -and $okH)) { throw "Row $($i + 2): not a number: '$($rows[$i].angle_deg)', '$($rows[$i].hold_s)'" }
    '{0}:{1}' -f $angle.ToString($inv), $hold.ToString($inv)
}

$cmd = 's ' + ($steps -join ',')
if ($cmd.Length -gt $MaxChars) { throw "Command is $($cmd.Length) characters; the Arduino takes at most $MaxChars. Split the sweep." }

$cmd | Set-Clipboard
Write-Host "$($rows.Count) steps copied to the clipboard. Paste into the Serial Monitor and send:"
Write-Host $cmd
