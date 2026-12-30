# What does the virus scanner of Windows say about the published files? With its cloud, as on a computer at home.
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force shots | Out-Null
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
function Shot($name) {
    $b = [System.Windows.Forms.SystemInformation]::VirtualScreen
    $p = New-Object System.Drawing.Bitmap $b.Width, $b.Height
    $g = [System.Drawing.Graphics]::FromImage($p)
    try { $g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size); $p.Save("$PWD\shots\$name.png"); "picture $name" } catch { "no picture: $_" }
}
$mp = "$env:ProgramFiles\Windows Defender\MpCmdRun.exe"
(Get-CimInstance Win32_OperatingSystem).Caption
'-- the scanner as it is at home'
$x = (Get-MpPreference).ExclusionPath; if ($x) { Remove-MpPreference -ExclusionPath $x }
Set-MpPreference -DisableRealtimeMonitoring $false -DisableIOAVProtection $false -DisableBehaviorMonitoring $false -DisableBlockAtFirstSeen $false -DisableArchiveScanning $false -DisableScriptScanning $false -MAPSReporting 2 -SubmitSamplesConsent 3 -CloudBlockLevel 2 -CloudExtendedTimeout 50 -PUAProtection 1
Start-Service WinDefend -ErrorAction SilentlyContinue
& $mp -SignatureUpdate | Select-Object -Last 2
& $mp -ValidateMapsConnection | Select-Object -Last 2
Get-MpComputerStatus | Format-List AMRunningMode, AMServiceEnabled, RealTimeProtectionEnabled, IoavProtectionEnabled, BehaviorMonitorEnabled, AntivirusSignatureVersion, AntivirusSignatureLastUpdated, SmartAppControlState
Get-MpPreference | Format-List MAPSReporting, SubmitSamplesConsent, CloudBlockLevel, PUAProtection, ExclusionPath
$work = "$env:USERPROFILE\Downloads\trial"; New-Item -ItemType Directory -Force $work | Out-Null
'-- does it find the harmless test file of all scanners?'
$t = 'X5O!P%@AP[4\PZX54(P^)7CC)7}$' + 'EICAR-STANDARD-' + 'ANTIVIRUS-TEST-FILE!$H+H*'
try { [IO.File]::WriteAllText("$work\test.txt", $t) } catch { "refused: $($_.Exception.Message)" }
& $mp -Scan -ScanType 3 -File "$work\test.txt" -DisableRemediation | Select-Object -Last 6; "exit $LASTEXITCODE"
Remove-Item "$work\test.txt" -Force -ErrorAction SilentlyContinue
$from = if ($env:FROM) { $env:FROM } else { 'https://github.com/zerodram/zerodram/releases/latest/download' }
if ($env:LOCAL) { Copy-Item $env:LOCAL "$work\ZeroDRAM-windows.zip" } else { curl.exe -sSfL -o "$work\ZeroDRAM-windows.zip" "$from/ZeroDRAM-windows.zip" }
$mark = "[ZoneTransfer]`r`nZoneId=3`r`nReferrerUrl=https://github.com/zerodram/zerodram`r`nHostUrl=$from/ZeroDRAM-windows.zip"
Set-Content "$work\ZeroDRAM-windows.zip" -Stream Zone.Identifier -Value $mark
'-- the package'
& $mp -Scan -ScanType 3 -File "$work\ZeroDRAM-windows.zip" -DisableRemediation | Select-Object -Last 12; "exit $LASTEXITCODE"
Expand-Archive "$work\ZeroDRAM-windows.zip" $work -Force
foreach ($f in Get-ChildItem $work -Recurse -Filter *.exe) {
    Set-Content $f.FullName -Stream Zone.Identifier -Value $mark
    "-- $($f.Name), $($f.Length) bytes, $((Get-FileHash $f.FullName).Hash.ToLower())"
    & $mp -Scan -ScanType 3 -File $f.FullName -DisableRemediation | Select-Object -Last 12; "exit $LASTEXITCODE"
}
'-- opened as in the Explorer, with the mark of a file from the internet'
$exe = (Get-ChildItem $work -Recurse -Filter *.exe | Where-Object Name -ne 'zerodram-reader.exe' | Sort-Object { $_.FullName.Length } | Select-Object -First 1).FullName; $exe
(New-Object -ComObject Shell.Application).ShellExecute($exe)
Start-Sleep 12; Shot 'opened'
Get-Process | Where-Object { $_.MainWindowTitle -or $_.Name -like '*zerodram*' -or $_.Name -like '*smartscreen*' } | ForEach-Object { "$($_.Name) | $($_.MainWindowTitle)" }
"the page answers $(curl.exe -s -o NUL -w '%{http_code}' http://127.0.0.1:47381/)"
'-- without the mark'
Get-ChildItem $work -Recurse -Filter *.exe | Unblock-File
if ((curl.exe -s -o NUL -w '%{http_code}' http://127.0.0.1:47381/) -ne '200') { (New-Object -ComObject Shell.Application).ShellExecute($exe) }
Start-Sleep 30; Shot 'unblocked'
"the page answers $(curl.exe -s -o NUL -w '%{http_code}' http://127.0.0.1:47381/)"
Get-Process | Where-Object { $_.MainWindowTitle -or $_.Name -like '*zerodram*' } | ForEach-Object { "$($_.Name) | $($_.MainWindowTitle)" }
Start-Sleep 60
'-- what the scanner has found in all this'
Get-MpThreatDetection | Format-List ThreatID, ProcessName, Resources, InitialDetectionTime
Get-MpThreat | Format-List ThreatName, SeverityID, Resources
Get-WinEvent -LogName 'Microsoft-Windows-Windows Defender/Operational' -MaxEvents 60 -ErrorAction SilentlyContinue | Where-Object { $_.Id -in 1006, 1007, 1008, 1015, 1116, 1117, 1118, 1119, 1121, 1122, 1123, 1124, 1125, 1126, 1127 } | ForEach-Object { "$($_.Id) $($_.TimeCreated) $($_.Message.Substring(0, [Math]::Min(700, $_.Message.Length)))" }
Get-ChildItem $work -Recurse -File | ForEach-Object { "$($_.Length) $($_.FullName.Substring($work.Length))" }
exit 0
