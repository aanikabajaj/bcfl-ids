<#
Near-real-time capture for the live run. Run in an ADMINISTRATOR PowerShell and leave it open:

  powershell -ExecutionPolicy Bypass -File real_device\live_capture.ps1 -Name live1

It records the two phones' packets with pktmon in short pieces (default 10 s). As soon as one piece ends the next starts (a gap of about a
second), and the finished piece is converted to a headers-only pcap (chunk_00001.pcap, ...) in captures\<Name>\chunks, which
`python -m real_device.edge_run --chunks ...` reads while the capture keeps running. Stop it by creating the file captures\<Name>\STOP
(or press Ctrl+C). Raw files are deleted as each piece is converted. Use only on your own network.
#>
param(
  [string]$Name = 'live1',
  [int]$ChunkSeconds = 10,
  [string[]]$PhoneIp = @('192.168.1.14', '192.168.1.33')
)
$ErrorActionPreference = 'Continue'
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { throw 'Open PowerShell with Run as administrator, then run this again.' }

$here = $PSScriptRoot
$root = Split-Path $here -Parent
$dir = Join-Path $here "captures\$Name"
$chunks = Join-Path $dir 'chunks'
New-Item -ItemType Directory -Force $chunks | Out-Null
$stopFile = Join-Path $dir 'STOP'
Remove-Item $stopFile -ErrorAction SilentlyContinue
$py = Join-Path $root '.venv\Scripts\python.exe'

pktmon stop 2>&1 | Out-Null
pktmon filter remove | Out-Null
$i = 0
foreach ($ip in $PhoneIp) { $i++; pktmon filter add "phone$i" -i $ip | Out-Null }

function Convert-Piece($n) {
  $etl = Join-Path $dir ("piece_{0:D5}.etl" -f $n)
  $png = Join-Path $dir ("piece_{0:D5}.pcapng" -f $n)
  $tmp = Join-Path $chunks ("chunk_{0:D5}.tmp" -f $n)
  $fin = Join-Path $chunks ("chunk_{0:D5}.pcap" -f $n)
  pktmon etl2pcap $etl --out $png | Out-Null
  Push-Location $root
  try { & $py -m real_device.strip_capture $png $tmp | Out-Null } finally { Pop-Location }
  if (Test-Path $tmp) { Move-Item $tmp $fin -Force }      # the reader only sees finished files
  Remove-Item $etl, $png -ErrorAction SilentlyContinue
}

[DateTimeOffset]::UtcNow.ToUnixTimeSeconds() | Set-Content (Join-Path $dir 'capture_start_epoch.txt')
"Live capture of $($PhoneIp -join ', ') in $ChunkSeconds s pieces. Create $stopFile to stop."
$n = 1
pktmon start --capture --comp nics --pkt-size 128 --file-name (Join-Path $dir ("piece_{0:D5}.etl" -f $n)) --file-size 2048 | Out-Null
try {
  while (-not (Test-Path $stopFile)) {
    $t = 0
    while ($t -lt $ChunkSeconds -and -not (Test-Path $stopFile)) { Start-Sleep -Seconds 1; $t++ }
    pktmon stop | Out-Null
    $done = $n; $n++
    if (-not (Test-Path $stopFile)) {
      pktmon start --capture --comp nics --pkt-size 128 --file-name (Join-Path $dir ("piece_{0:D5}.etl" -f $n)) --file-size 2048 | Out-Null
    }
    Convert-Piece $done
    "piece $done converted at $(Get-Date -Format HH:mm:ss)"
  }
}
finally {
  pktmon stop 2>&1 | Out-Null
  'Live capture stopped.'
}
