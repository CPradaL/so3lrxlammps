# Local validation — 0.5.0-rc1, 2026-10-23

Environment: local macOS ARM64, Apple C++20 host compiler and Python 3.
This record does not represent a CUDA build or MeluXina job.

| Check actually performed | Result |
|---|---|
| Existing release shell syntax, runtime-command documentation, source integration entries | PASS |
| Element symbol/atomic-number parser | PASS |
| PME settings defaults and malformed/duplicate/overflow inputs | PASS |
| Exact 64-bit pair decode and current minimum-image cutoff tests | PASS |
| Electrostatic/interpolation analytic derivative tests | PASS |
| Dispersion real/C6 reciprocal analytic derivative tests | PASS |
| Fused spectral reductions versus literal separate component formulas | PASS |
| Model constants alignment: unchanged payload/tensor hashes, no overwrite | PASS |
| C++ model loader accepts aligned legacy file and a model file with a C6-ratio head | PASS |
| C++ degree-layout, legacy architecture descriptor and seven capability-rejection cases | PASS |
| Python converter syntax and new PME test-program syntax | PASS |
| Old Pair/turbo adapters and bundled model bytes preserved | PASS |
| Exactly eight shared numerical files equal normalized accepted dev22 versions | PASS |
| Unchanged scalar/backend math and default settings substitution audit | PASS |
| Private PME include closure and absence of cluster paths/development namespaces | PASS |
| Saved-reference comparator I/O: synthetic positive result and injected-error rejection | PASS |
| MPI frame/task/candidate helper tests compile against local MPICH | PASS |

The reference-comparator unit check uses synthetic output equal to saved JAX
arrays; it tests the reader/checker, **not the Pair's GPU evaluation**.

Real local MPI execution was attempted but blocked during MPICH initialization
(`OFI ep_enable: Operation not permitted`). It was not counted as a passed MPI
runtime test. CUDA compilation, cuFFT/GPU execution, clean-package multi-rank
and multi-node tests, and external-plugin loading are **NOT RUN** here.

Release manifest and archive integrity are checked during packaging. The
machine-readable preservation/math audit is `PACKAGING_AUDIT.json`.
Run the clean-cluster gates in `RELEASE_CHECKLIST.md` before final promotion.
