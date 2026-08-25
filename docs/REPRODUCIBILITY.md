# Reproducibility boundary

This public repository is an implementation release. It is designed to make
the method inspectable and to support workflow reproduction with measurements
collected by the user. It intentionally excludes the original paper's full
experimental artifact.

## Reproducible from this repository

- construction and encoding of the mixed configuration space;
- capability validation and contract generation;
- deterministic CA-HAPT hybrid-anchor selection;
- target-only and source-aware optimizer logic;
- observation-cost ledger semantics;
- grid collection, offline replay, and baseline interfaces;
- unit and interface tests that do not depend on private paper assets.

## Requires user-supplied resources

- pretrained model weights;
- prompts or an external dataset;
- generated reference images;
- source- and target-hardware measurements;
- sufficient GPU hardware and a compatible CUDA/software stack.

The repository does not promise numerical identity with the manuscript when a
different model revision, prompt set, GPU, driver, kernel, or dependency stack
is used. These changes define a new experimental context and should be recorded
alongside the resulting measurements.
