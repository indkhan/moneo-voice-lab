# Start the expP pipeline as a process that outlives the terminal or agent session that launched it.
# Usage (repository root):  powershell -File research/voice-duplex/experiments/expP-controller-finetune/launch.ps1 [-Run <id>]
param([string]$Run = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ"))
$root = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
$py = "$root\audio\experiments\expM\venv-cuda\Scripts\python.exe"
$logs = "$root\audio\experiments\expP\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$cmd = "cmd.exe /c `"set PYTHONUTF8=1&& `"$py`" -B `"$PSScriptRoot\pipeline.py`" $Run > `"$logs\pipeline-$Run.log`" 2>&1`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = $cmd; CurrentDirectory = $root}
"run=$Run pid=$($r.ProcessId) status=$logs\status.json"
