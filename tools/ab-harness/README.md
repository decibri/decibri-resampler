# ab-harness

A/B determinism harness for `decibri-resampler`. It verifies that a code
change does not move any output bit, by byte-comparing high-volume output
dumps from two builds of the crate. It is a development tool with its own
manifest; it is not part of the published package.

## Why the test suite is not enough

The crate's contract is bit-exact, deterministic output. `cargo test` passing
does not prove that contract holds across a change. The golden vectors in
`tests/quality.rs` pin cross-platform agreement over a few hundred outputs
each; they are blind to changes that move output bits at a rate of one in
millions. Measured examples: reversing the accumulation order of the tap loop,
or splitting the accumulator four ways, moves about one output sample by 1 ULP
per 10 to 20 million outputs, and the full test suite, all three golden
vectors included, passes on both, because the f64 accumulator absorbs almost
every reordering at golden-vector scale.

The instrument that detects changes at that scale is a high-volume A/B
comparison against the pre-change build.

## Two independent instruments, both required

Output A/B and the coefficient byte-compare are independent instruments, and
neither substitutes for the other. Output A/B proves that no output bit moved;
it cannot see a coefficient change that does not propagate to any output. The
proven case is the sign of an exactly zero coefficient: a signed-zero tap
contributes nothing to any sum, so a mirroring defect that moved zero-slot
signs in five of six prototype arrays was invisible across 78 million A/B
outputs and was caught only by byte-comparing the coefficient arrays
themselves. The coefficient byte-compare proves the constructed arrays are
bit-identical between two builds: the f64 prototypes and the decomposed
tables the engines actually read (the crate's unit tests additionally pin
both with stored FNV-1a hashes). Any change touching the arithmetic or the
coefficient path (the tap loops, the accumulation order, coefficient
construction, the table decomposition) must be verified with both
instruments before it ships: output A/B at ten million or more outputs per
pair, and a byte-compare of every coefficient array against the pre-change
build.

## Binaries

- `dump <in_rate> <out_rate> <target_outputs> <out_path>`: deterministic
  multi-stream run, written as raw little-endian f32. One fixed PRNG drives
  the signal, the chunk sizes (1 to 4096, biased toward 1, with occasional
  empty `process` calls), and the stream lengths (20k to 220k inputs). Every
  stream ends in a `flush` followed by an explicit `reset` (process after
  flush is rejected from 0.4.0, so the restart is always explicit; under
  0.3.1 and earlier the explicit reset produces the same output as the
  removed auto-restart, so dumps are comparable across that boundary). Chunk
  seams, flush tails, and the reset restart are therefore exercised at
  volume. Identical builds produce identical files.
- `cmp <file_a> <file_b>`: byte-compares two dumps sample-for-sample and
  reports the total sample count, the number of differing samples, the maximum
  ULP distance, and the first differing indices. `diffs=0` is the pass
  criterion, and the exit code enforces it: 0 only when the files are
  bit-identical, 1 when any sample differs, 2 on a usage error or a length
  mismatch (itself a finding), and a missing or unreadable input aborts by
  panic (exit 101, also nonzero). A script or CI wiring can gate on the
  exit code alone.
- `bench <in_rate> <out_rate> [seconds=60] [iters=10]`: steady-state
  throughput; processes deterministic audio in 480-sample chunks and reports
  the median iteration time.
- `construct <in_rate> <out_rate> [reps=50]`: construction timing; reports the
  median and minimum wall time of `PolyphaseResampler::new`.

## Running an A/B verification

Dump the changed build (from this directory):

```
cargo run --release --bin dump -- 48000 16000 10500000 new-48000-16000.raw
```

Produce the same dump from the pre-change crate: check out the baseline
revision into a second directory (for example with `git worktree add`), copy
this `tools/ab-harness` directory into it if that revision predates the
harness, and run the identical dump command there.

Compare the two files:

```
cargo run --release --bin cmp -- base-48000-16000.raw new-48000-16000.raw
```

The standard verification set covers both engines in both directions, at ten
million or more outputs per pair (each dump is about 40 MiB):

| pair | engine |
| --- | --- |
| 48000 -> 16000 | exact, L = 1 |
| 44100 -> 16000 | exact, L = 160 |
| 16000 -> 48000 | exact, L = 3 |
| 44101 -> 16000 | general |
| 16000 -> 44101 | general |

The required result is `diffs=0` on every pair. A single differing sample
means the change moves output bits: it breaks the determinism contract with
prior output, invalidates the golden vectors' anchor to shipped output, and
must not ship as a patch release.
