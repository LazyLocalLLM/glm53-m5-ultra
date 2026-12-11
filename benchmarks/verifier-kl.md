# Teacher-forced verifier measurements

KL is computed over all 154,880 vocabulary entries in the serial-to-candidate direction. The large-margin column counts changed top tokens whose serial top-two margin exceeds 0.5. Width counts refer to input rows per target pass.

| Configuration | Width | Positions | Top-1 agreement | Mean KL | p99 KL | Large-margin changes |
|---|---:|---:|---:|---:|---:|---:|
| noise | 1 | 4928 | 100.000% | 0 | 0 | 0 |
| sparse_parts | 1 | 4928 | 97.179% | 0.0130276 | 0.197781 | 37 |
| sparse_parts | 2 | 4928 | 97.281% | 0.012857 | 0.192515 | 36 |
| sparse_parts | 3 | 4928 | 97.281% | 0.0130313 | 0.191126 | 35 |
| sparse_parts | 4 | 4928 | 97.321% | 0.0129492 | 0.193038 | 35 |
| sparse_parts | 5 | 4928 | 97.281% | 0.0130681 | 0.192335 | 31 |
| sparse_parts | 6 | 4928 | 97.200% | 0.012543 | 0.184236 | 33 |
| sparse_parts | 7 | 4928 | 97.342% | 0.012266 | 0.181035 | 30 |
| sparse_parts | 8 | 4928 | 97.220% | 0.0125676 | 0.184236 | 34 |
| baseline | 1 | 4928 | 100.000% | 0 | 0 | 0 |
| baseline | 2 | 4928 | 99.899% | 0.000533554 | 0.00477651 | 1 |
| baseline | 3 | 4928 | 99.736% | 0.000987484 | 0.0287156 | 2 |
| baseline | 4 | 4928 | 99.858% | 0.000873394 | 0.0176639 | 1 |
| baseline | 5 | 4928 | 99.696% | 0.00112616 | 0.0281035 | 2 |
| baseline | 6 | 4928 | 99.655% | 0.00118083 | 0.0291813 | 2 |
| baseline | 7 | 4928 | 99.899% | 0.000859312 | 0.0198349 | 1 |
| baseline | 8 | 4928 | 99.736% | 0.00124798 | 0.0282365 | 2 |
