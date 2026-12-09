<#
Start or stop a packet capture of one phone's traffic with Windows' built-in pktmon. Run in an ADMINISTRATOR PowerShell.

  powershell -ExecutionPolicy Bypass -File real_device\capture.ps1 -Action start -Name test1
  powershell -ExecutionPolicy Bypass -File real_device\capture.ps1 -Action stop  -Name test1

Only packets to or from -PhoneIp on the Wi-Fi card are recorded, and only their first 128 bytes. On stop, the capture is converted to
headers.pcap (headers and real sizes only) and the raw files are deleted unless -KeepRaw is given. Use only on your own network.
#>
param(
  [Parameter(Mandatory)][ValidateSet('start', 'stop')][string]$Action,
  [string]$Name = 'test1',
  [string[]]$PhoneIp = @('192.168.1.14', '192.168.1.33'),   # Android, iPhone; a packet matching any of them is recorded
  [switch]$KeepRaw
)
$ErrorActionPreference = 'Continue'   # pktmon writes harmless notices to stderr, which 'Stop' would turn into errors; exit codes are checked below
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" } }
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { throw 'Open PowerShell with Run as administrator, then run this again.' }

$here = $PSScriptRoot
$root = Split-Path $here -Parent
$dir = Join-Path $here "captures\$Name"
New-Item -ItemType Directory -Force $dir | Out-Null
$etl = Join-Path $dir 'raw.etl'
$png = Join-Path $dir 'raw.pcapng'
$out = Join-Path $dir 'headers.pcap'
$py = Join-Path $root '.venv\Scripts\python.exe'

if ($Action -eq 'start') {
  pktmon stop 2>&1 | Out-Null                    # fine if it was not running
  pktmon filter remove | Out-Null
  $i = 0
  foreach ($ip in $PhoneIp) { $i++; pktmon filter add "phone$i" -i $ip | Out-Null; Check "pktmon filter add $ip" }
  pktmon start --capture --comp nics --pkt-size 128 --file-name $etl --file-size 16384; Check 'pktmon start'
  [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() | Set-Content (Join-Path $dir 'capture_start_epoch.txt')
  "Capturing $($PhoneIp -join ', ') into $dir. Stop it with -Action stop."
}
else {
  pktmon stop; Check 'pktmon stop'
  [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() | Set-Content (Join-Path $dir 'capture_stop_epoch.txt')
  pktmon etl2pcap $etl --out $png; Check 'pktmon etl2pcap'
  Push-Location $root
  try { & $py -m real_device.strip_capture $png $out } finally { Pop-Location }
  if (-not $KeepRaw -and (Test-Path $out)) { Remove-Item $etl, $png -ErrorAction SilentlyContinue; 'Raw capture files deleted; headers.pcap kept.' }
}
