pragma circom 2.0.0;

// The commitment of norm_bound.circom, and nothing else. The server runs this on an update it received to learn the commitment
// a device's proof must carry. norm_bound.circom is the reference: a test checks that both give the same commitment.

include "circomlib/circuits/bitify.circom";
include "circomlib/circuits/poseidon.circom";

template Commit(n, K) {
    var P = 253 \ K;
    var packedCount = (n + P - 1) \ P;
    var calls = (packedCount + 14) \ 15;

    signal input q[n];
    signal output commitment;

    component bits[n];
    signal shifted[n];
    for (var i = 0; i < n; i++) {
        shifted[i] <== q[i] + (1 << (K - 1));
        bits[i] = Num2Bits(K);
        bits[i].in <== shifted[i];
    }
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

component main = Commit(4000, 16);