# Start the GPU queue runner detached, unless one is already running. Safe to call any time; the scheduled task
# "MoneoGpuQueue" calls it every 10 minutes so a killed runner comes back on its own (README).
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
# No cmd.exe wrapper: the runner writes its own log, so no console sits between it and a stray Ctrl+C.
$cmd = "`"$py`" -B `"$PSScriptRoot\runner.py`" --log `"$q\logs\runner.log`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = $cmd; CurrentDirectory = $root}
"started runner pid=$($r.ProcessId); status=$q\status.json"
