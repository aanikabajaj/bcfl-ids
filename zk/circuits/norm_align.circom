pragma circom 2.0.0;

// Claim about a committed update q and a committed reference m (the round's coordinate median), without revealing q:
// "these are the commitments to q and to m, and their squared lengths and dot product are exactly these numbers".
//
// q[i], m[i]  private  integers in [-2^(K-1), 2^(K-1)), rounded and clipped by the prover beforehand
// outputs (all public): commitQ, commitM (Poseidon commitments, the same as commit_only.circom gives), energyQ = sum q^2,
//   energyM = sum m^2, dotShifted = sum q*m + n * 2^(2K-2), so that it is never negative as a field number.
//
// There is no comparison inside. Whoever holds the public numbers checks the rule outside the circuit, with plain integers:
// energyQ <= bound (the size rule) and dot >= 0 and den^2 * dot^2 >= num^2 * energyQ * energyM (cosine >= num / den, the direction rule).
// A device that fails the rule can still make a valid proof: it proves what it holds, and the numbers show that it fails.
// Every element is range-checked, so the sums cannot wrap around the field.

include "circomlib/circuits/bitify.circom";
include "circomlib/circuits/poseidon.circom";

// Poseidon commitment of n shifted (non-negative, K-bit) numbers: P = floor(253 / K) packed into one field number, 15 of those per call.
template PackedCommit(n, K) {
    var P = 253 \ K;
    var packedCount = (n + P - 1) \ P;
    var calls = (packedCount + 14) \ 15;

    signal input shifted[n];
    signal output out;

    signal packed[calls * 15];
    for (var j = 0; j < calls * 15; j++) {
        var acc = 0;
        for (var t = 0; t < P; t++) {
            if (j * P + t < n) acc += shifted[j * P + t] * (1 << (K * t));
        }
        packed[j] <== acc;
    }
    component hash[calls];
    signal state[calls + 1];
    state[0] <== 0;
    for (var c = 0; c < calls; c++) {
        hash[c] = Poseidon(16);
        hash[c].inputs[0] <== state[c];
        for (var s = 0; s < 15; s++) hash[c].inputs[s + 1] <== packed[c * 15 + s];
        state[c + 1] <== hash[c].out;
    }
    out <== state[calls];
}

template NormAlign(n, K) {
    signal input q[n];
    signal input m[n];
    signal output commitQ;
    signal output commitM;
    signal output energyQ;
    signal output energyM;
    signal output dotShifted;

    component qBits[n];
    component mBits[n];
    signal qShifted[n];
    signal mShifted[n];
    signal qq[n];
    signal mm[n];
    signal qm[n];
    var sumQ = 0;
    var sumM = 0;
    var sumD = 0;
    for (var i = 0; i < n; i++) {
        qShifted[i] <== q[i] + (1 << (K - 1));
        qBits[i] = Num2Bits(K);
        qBits[i].in <== qShifted[i];
        mShifted[i] <== m[i] + (1 << (K - 1));
        mBits[i] = Num2Bits(K);
        mBits[i].in <== mShifted[i];
        qq[i] <== q[i] * q[i];
        mm[i] <== m[i] * m[i];
        qm[i] <== q[i] * m[i];
        sumQ += qq[i];
        sumM += mm[i];
        sumD += qm[i];
    }
    energyQ <== sumQ;
    energyM <== sumM;
    dotShifted <== sumD + n * (1 << (2 * K - 2));

    component cq = PackedCommit(n, K);
    component cm = PackedCommit(n, K);
    for (var i = 0; i < n; i++) {
        cq.shifted[i] <== qShifted[i];
        cm.shifted[i] <== mShifted[i];
    }
    commitQ <== cq.out;
    commitM <== cm.out;
}
