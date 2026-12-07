# Build what bcfl_ids/zk.py needs: for the chunk layout the proving circuit for 4,000 numbers, its keys and a commit-only circuit; for the
# single layout the same for the whole update (23,819 numbers).
#   powershell -File zk\scripts\build.ps1 [-OutDir zk\build] [-SkipSingle] [-SkipChunks]
# Needs tools\circom\circom.exe and zk\node_modules (npm install in zk). The setup files are made here on first use and are for testing
# only, ONE contributor: 2^17 for the chunk layout (about 15 minutes) and 2^20 for the single layout (about 40 minutes, then "prepare
# phase 2" about 2 hours on 22 cores; it must not be interrupted, check_ptau.cjs refuses a file that was). The single layout's key then
# takes about 3 minutes. Running this into the default folder replaces a proving key only when -Force is given for the single layout
# (the chunk key is always rebuilt); after a new key, blockchain/contracts/NormVerifier.sol or SingleNormVerifier.sol and the fixtures in
# blockchain/test/fixtures must be made again (see make_fixture.py).
# -Ptau <file> uses that prepared setup file for every layout (for example a public ceremony's, powersOfTau28_hez_final_20.ptau from the
# snarkjs README; check its published blake2b hash first) instead of making test ones here. The second, per-circuit step stays one local
# contribution either way.
param([string]$OutDir = "zk\build", [switch]$SkipSingle, [switch]$SkipChunks, [switch]$SkipAlign, [switch]$Force, [string]$Ptau = "")
$ErrorActionPreference = "Stop"
$root = Split-Path (Split-Path $PSScriptRoot)
Set-Location $root
$snark = "zk\node_modules\snarkjs\build\cli.cjs"
$circom = "tools\circom\circom.exe"

function Ensure-Ptau([int]$power) {
    if ($Ptau) {
        node zk\scripts\check_ptau.cjs $Ptau | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "$Ptau is not a complete prepared setup file" }
        return $Ptau
    }
    $final = "zk\build\pot$power`_final.ptau"   # the setup file is shared, whatever the output folder
    if (-not (Test-Path $final)) {
        New-Item -ItemType Directory -Force zk\build | Out-Null
        node --max-old-space-size=7168 $snark powersoftau new bn128 $power "zk\build\pot$power`_0.ptau"
        node --max-old-space-size=7168 $snark powersoftau contribute "zk\build\pot$power`_0.ptau" "zk\build\pot$power`_1.ptau" --name=local-test "-e=$(Get-Random) local feasibility test only"
        node --max-old-space-size=7168 $snark powersoftau prepare phase2 "zk\build\pot$power`_1.ptau" $final
    }
    node zk\scripts\check_ptau.cjs $final | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "$final is incomplete (an interrupted 'prepare phase2'). Delete it and run again; setup would hang on it." }
    return $final
}

function Build-Layout([int]$n, [string]$ptau, [string]$prove, [string]$commit) {
    New-Item -ItemType Directory -Force $prove, $commit | Out-Null
    [IO.File]::WriteAllText("$root\$prove\main.circom", "pragma circom 2.0.0;`ninclude `"$((Resolve-Path zk\circuits).Path.Replace('\','/'))/norm_bound.circom`";`ncomponent main {public [bound2]} = NormBound($n, 16);`n")
    & $circom "$prove\main.circom" --r1cs --wasm --sym -l zk\node_modules -o $prove
    node --max-old-space-size=7168 $snark groth16 setup "$prove\main.r1cs" $ptau "$prove\key0.zkey"
    node --max-old-space-size=7168 $snark zkey contribute "$prove\key0.zkey" "$prove\key.zkey" --name=local-test "-e=$(Get-Random) local feasibility test only"
    node $snark zkey export verificationkey "$prove\key.zkey" "$prove\vkey.json"
    # the commit-only circuit is commit_only.circom with this layout's size
    $text = [IO.File]::ReadAllText("$root\zk\circuits\commit_only.circom").Replace("Commit(4000, 16)", "Commit($n, 16)")
    [IO.File]::WriteAllText("$root\$commit\commit_only.circom", $text)
    & $circom "$commit\commit_only.circom" --r1cs --wasm -l zk\node_modules -o $commit
}

if (-not $SkipChunks) { Build-Layout 4000 (Ensure-Ptau 17) "$OutDir\n4000" "$OutDir\commit4000" }
if (-not $SkipSingle) {
    if ((Test-Path "$OutDir\n23819\key.zkey") -and -not $Force) { "single layout: $OutDir\n23819\key.zkey exists, kept (use -Force to rebuild)" }
    else { Build-Layout 23819 (Ensure-Ptau 20) "$OutDir\n23819" "$OutDir\commit23819" }
    if (-not (Test-Path "$OutDir\commit23819\commit_only_js\commit_only.wasm")) {   # a key from before the commit circuit existed
        $commit = "$OutDir\commit23819"; New-Item -ItemType Directory -Force $commit | Out-Null
        [IO.File]::WriteAllText("$root\$commit\commit_only.circom", [IO.File]::ReadAllText("$root\zk\circuits\commit_only.circom").Replace("Commit(4000, 16)", "Commit(23819, 16)"))
        & $circom "$commit\commit_only.circom" --r1cs --wasm -l zk\node_modules -o $commit
    }
}
if (-not $SkipAlign) {   # the direction-and-size circuit (norm_align.circom), chunks of 4,000, 2^18 setup file (about 25 minutes)
    $align = "$OutDir\align4000"
    if ((Test-Path "$align\key.zkey") -and -not $Force) { "align layout: $align\key.zkey exists, kept (use -Force to rebuild)" }
    else {
        New-Item -ItemType Directory -Force $align | Out-Null
        [IO.File]::WriteAllText("$root\$align\main.circom", "pragma circom 2.0.0;`ninclude `"$((Resolve-Path zk\circuits).Path.Replace('\','/'))/norm_align.circom`";`ncomponent main = NormAlign(4000, 16);`n")
        & $circom "$align\main.circom" --r1cs --wasm --sym -l zk\node_modules -o $align
        $ptau18 = Ensure-Ptau 18
        node --max-old-space-size=7168 $snark groth16 setup "$align\main.r1cs" $ptau18 "$align\key0.zkey"
        node --max-old-space-size=7168 $snark zkey contribute "$align\key0.zkey" "$align\key.zkey" --name=local-test "-e=$(Get-Random) local feasibility test only"
        node $snark zkey export verificationkey "$align\key.zkey" "$align\vkey.json"
    }
    if (-not (Test-Path "$OutDir\commit4000\commit_only_js\commit_only.wasm")) { Build-Layout 4000 (Ensure-Ptau 17) "$OutDir\n4000" "$OutDir\commit4000" }
}
"built into $OutDir"
