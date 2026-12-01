# Start the GPU queue runner detached, unless one is already running. Safe to call any time.
# Usage (repository root):  powershell -File research/voice-duplex/gpu-queue/launch.ps1
$root = (Resolve-Path "$PSScriptRoot\..\..\..").Path
$q = "$root\audio\gpu-queue"
New-Item -ItemType Directory -Force "$q\logs" | Out-Null
if (Test-Path "$q\runner.pid") {
    $old = Get-Content "$q\runner.pid"
    $p = Get-CimInstance Win32_Process -Filter "ProcessId=$old" -ErrorAction SilentlyContinue
    if ($p -and $p.CommandLine -like "*runner.py*") { "runner already running pid=$old"; exit 0 }
}
$py = "$root\audio\experiments\expM\venv-cuda\Scripts\python.exe"
$cmd = "cmd.exe /c `"set PYTHONUTF8=1&& `"$py`" -B `"$PSScriptRoot\runner.py`" >> `"$q\logs\runner.log`" 2>&1`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = $cmd; CurrentDirectory = $root}
"started runner pid=$($r.ProcessId) (cmd wrapper); status=$q\status.json"
