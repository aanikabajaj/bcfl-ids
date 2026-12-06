# One full proof at size n, timing each step and recording the peak memory of each program.
#   powershell -File zk\scripts\run_size.ps1 -N 1000 -Power 16
param([int]$N, [int]$Power, [int]$HeapGB = 11)
$ErrorActionPreference = "Stop"
$root = Split-Path (Split-Path $PSScriptRoot)
Set-Location $root
$snark = "zk\node_modules\snarkjs\build\cli.cjs"
$d = "zk\build\n$N"
$ptau = "zk\build\pot$Power`_final.ptau"
$rows = @()

function Step($name, $file, $arguments) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $file -ArgumentList $arguments -NoNewWindow -PassThru -RedirectStandardOutput "$d\step.out" -RedirectStandardError "$d\step.err"
    $null = $p.Handle   # keeps the exit code available once it finishes
    $peak = 0
    while (-not $p.HasExited) { try { $p.Refresh(); $peak = [math]::Max($peak, $p.PeakWorkingSet64) } catch {}; Start-Sleep -Milliseconds 250 }
    $p.WaitForExit(); $sw.Stop()
    if ($p.ExitCode -ne 0) { Get-Content "$d\step.err" -Tail 5; throw "$name failed (exit $($p.ExitCode))" }
    $row = [pscustomobject]@{ n = $N; step = $name; seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1); peak_gb = [math]::Round($peak / 1GB, 2) }
    $script:rows += $row; "{0,-26} {1,8:N1} s   peak {2,5:N2} GB" -f $name, $row.seconds, $row.peak_gb
}

$node = (Get-Command node).Source
$heap = "--max-old-space-size=$($HeapGB * 1024)"
if (-not (Test-Path $ptau)) {
    Step "ptau: new" $node "$heap $snark powersoftau new bn128 $Power zk\build\pot$Power`_0.ptau"
    Step "ptau: contribute" $node "$heap $snark powersoftau contribute zk\build\pot$Power`_0.ptau zk\build\pot$Power`_1.ptau --name=local-test -e=`"$(Get-Random) local feasibility test only`""
    Step "ptau: prepare phase 2" $node "$heap $snark powersoftau prepare phase2 zk\build\pot$Power`_1.ptau $ptau"
}
node zk\scripts\check_ptau.cjs $ptau; if ($LASTEXITCODE -ne 0) { throw "$ptau is incomplete (an interrupted 'prepare phase2'). Delete it and run again; setup would hang on it." }
Step "setup" $node "$heap $snark groth16 setup $d\main.r1cs $ptau $d\key0.zkey"
Step "setup: contribute" $node "$heap $snark zkey contribute $d\key0.zkey $d\key.zkey --name=local-test -e=`"$(Get-Random) local feasibility test only`""
Step "export verification key" $node "$heap $snark zkey export verificationkey $d\key.zkey $d\vkey.json"
& .\.venv\Scripts\python.exe zk\scripts\make_input.py $N "$d\input.json"
Step "witness" $node "$d\main_js\generate_witness.js $d\main_js\main.wasm $d\input.json $d\witness.wtns"
Step "prove" $node "$heap $snark groth16 prove $d\key.zkey $d\witness.wtns $d\proof.json $d\public.json"
Step "verify" $node "$snark groth16 verify $d\vkey.json $d\public.json $d\proof.json"
$summary = [ordered]@{
    n = $N; constraints = (Get-Content "$d\main.sym" | Measure-Object -Line).Lines
    zkey_mb = [math]::Round((Get-Item "$d\key.zkey").Length / 1MB, 1); proof_bytes = (Get-Item "$d\proof.json").Length
    vkey_bytes = (Get-Item "$d\vkey.json").Length; public_signals = (Get-Content "$d\public.json" -Raw | ConvertFrom-Json).Count
    steps = $rows
}
$summary | ConvertTo-Json -Depth 4 | Set-Content -Encoding ascii "$d\result.json"
"proof {0} bytes, verification key {1} bytes, setup key {2} MB" -f $summary.proof_bytes, $summary.vkey_bytes, $summary.zkey_mb
