$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force shots | Out-Null
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
function Shot($name) {
    $b = [System.Windows.Forms.SystemInformation]::VirtualScreen
    $p = New-Object System.Drawing.Bitmap $b.Width, $b.Height
    $g = [System.Drawing.Graphics]::FromImage($p)
    try { $g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size); $p.Save("$PWD\shots\$name.png"); "picture $name $($b.Width) x $($b.Height)" } catch { "no picture: $_" }
}
(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_OperatingSystem).Caption
$from = 'https://github.com/zerodram/zerodram/releases/latest/download'
curl.exe -sSfL -o file.zip "$from/ZeroDRAM-windows.zip"; curl.exe -sSfL -o SHA256SUMS "$from/SHA256SUMS"
$sum = (Get-FileHash file.zip).Hash.ToLower(); if (Select-String -Path SHA256SUMS -Pattern $sum -Quiet) { 'the checksum is right' } else { 'WRONG CHECKSUM'; exit 1 }
Expand-Archive file.zip $env:USERPROFILE\Downloads\ZeroDRAM-windows
$dir = "$env:USERPROFILE\Downloads\ZeroDRAM-windows\ZeroDRAM"; Get-ChildItem $dir | ForEach-Object { "$($_.Length) $($_.Name)" }
& $dir\zerodram.exe version
if ($LASTEXITCODE) { "it does not start: $LASTEXITCODE"; exit 1 }
'-- a double click without a model'
$p = Start-Process $dir\zerodram.exe -PassThru
for ($i = 0; $i -lt 60; $i++) { Start-Sleep 1; $c = curl.exe -s -o NUL -w '%{http_code}' http://127.0.0.1:47381/; if ($c -eq '200') { break } }
"the page answers $c after $i s"
Start-Sleep 20; Shot 'first'
Stop-Process -Id $p.Id; Get-Process msedge -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep 3
'-- a model, and a question on the command line'
$t = Get-Date; & $dir\zerodram.exe get deepseek-r1-8b 2>&1 | Select-Object -Last 2; "loaded in $([int]((Get-Date) - $t).TotalSeconds) s"
Get-ChildItem $env:LOCALAPPDATA\ZeroDRAM\models | ForEach-Object { "$($_.Length) $($_.Name)" }
$t = Get-Date; & $dir\zerodram.exe run $env:LOCALAPPDATA\ZeroDRAM\models\deepseek-r1-8b.zdram --max-tokens 60 --temperature 0 'The capital of France is'; "$([int]((Get-Date) - $t).TotalSeconds) s"
'-- a double click with a model, and a question on the keyboard'
$p = Start-Process $dir\zerodram.exe -PassThru
Start-Sleep 25; Shot 'model'
[System.Windows.Forms.SendKeys]::SendWait('What is 17 times 23?{ENTER}')
Start-Sleep 45; Shot 'answer'
Stop-Process -Id $p.Id
exit 0
