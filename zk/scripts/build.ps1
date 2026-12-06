# Build what bcfl_ids/zk.py needs: the proving circuit, its keys, and the commit-only circuit.
#   powershell -File zk\scripts\build.ps1 [-OutDir zk\build]
# Needs tools\circom\circom.exe and zk\node_modules (npm install in zk). The setup file (2^17) is made here on first use: about 15
# minutes, ONE contributor, for testing only. Running this into the default folder replaces the proving key, and then
# blockchain/contracts/NormVerifier.sol and blockchain/test/fixtures/norm_proof.json must be made again (see make_fixture.py).
param([string]$OutDir = "zk\build", [int]$Power = 17)
$ErrorActionPreference = "Stop"
$root = Split-Path (Split-Path $PSScriptRoot)
Set-Location $root
$snark = "zk\node_modules\snarkjs\build\cli.cjs"
$circom = "tools\circom\circom.exe"
$prove = "$OutDir\n4000"; $commit = "$OutDir\commit4000"
New-Item -ItemType Directory -Force $prove, $commit | Out-Null
$ptau = "zk\build\pot$Power`_final.ptau"   # the setup file is shared, whatever the output folder
if (-not (Test-Path $ptau)) {
    node $snark powersoftau new bn128 $Power "zk\build\pot$Power`_0.ptau"
    node $snark powersoftau contribute "zk\build\pot$Power`_0.ptau" "zk\build\pot$Power`_1.ptau" --name=local-test "-e=$(Get-Random) local feasibility test only"
    node $snark powersoftau prepare phase2 "zk\build\pot$Power`_1.ptau" $ptau
}
node zk\scripts\check_ptau.cjs $ptau; if ($LASTEXITCODE -ne 0) { throw "$ptau is incomplete (an interrupted 'prepare phase2'). Delete it and run again; setup would hang on it." }
[IO.File]::WriteAllText("$root\$prove\main.circom", "pragma circom 2.0.0;`ninclude `"$((Resolve-Path zk\circuits).Path.Replace('\','/'))/norm_bound.circom`";`ncomponent main {public [bound2]} = NormBound(4000, 16);`n")
& $circom "$prove\main.circom" --r1cs --wasm --sym -l zk\node_modules -o $prove
node $snark groth16 setup "$prove\main.r1cs" $ptau "$prove\key0.zkey"
node $snark zkey contribute "$prove\key0.zkey" "$prove\key.zkey" --name=local-test "-e=$(Get-Random) local feasibility test only"
node $snark zkey export verificationkey "$prove\key.zkey" "$prove\vkey.json"
& $circom zk\circuits\commit_only.circom --r1cs --wasm -l zk\node_modules -o $commit
"built into $OutDir"
