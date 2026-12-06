pragma circom 2.0.0;

// Claim: "the update I hold has squared length at most bound2", for a committed update, without revealing it.
//
// q[i]      private  the update, as integers in [-2^(K-1), 2^(K-1))  (rounded and clipped by the prover beforehand)
// bound2    public   the allowed squared length, in the same integer units
// commitment output  a Poseidon commitment to q, so the proof is tied to one particular update
//
// Each element is range-checked, so the sum of squares cannot wrap around the field, which is what makes the claim sound.
// The commitment packs P = floor(253 / K) elements into one field number and absorbs 15 of those per Poseidon call.

include "circomlib/circuits/bitify.circom";
include "circomlib/circuits/comparators.circom";
include "circomlib/circuits/poseidon.circom";

template NormBound(n, K) {
    var P = 253 \ K;
    var packedCount = (n + P - 1) \ P;
    var calls = (packedCount + 14) \ 15;

    signal input q[n];
    signal input bound2;
    signal output commitment;

    component bits[n];
    signal shifted[n];
    signal sq[n];
    var total = 0;
    for (var i = 0; i < n; i++) {
        shifted[i] <== q[i] + (1 << (K - 1));
        bits[i] = Num2Bits(K);          // 0 <= shifted < 2^K, so |q[i]| <= 2^(K-1)
        bits[i].in <== shifted[i];
        sq[i] <== q[i] * q[i];
        total += sq[i];
    }
    component fits = LessEqThan(64);    // total < 2^64 holds because n * 2^(2K-2) is far below it
    fits.in[0] <== total;
    fits.in[1] <== bound2;
    fits.out === 1;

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
    commitment <== state[calls];
}