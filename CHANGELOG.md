<!-- markdownlint-disable MD024 -->

# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Notable changes to `decibri-resampler`, by published version. The crate follows
semantic versioning; in the `0.x` range, minor versions may contain breaking
changes and patch versions do not.

## [0.4.1] - 2026-12-21

### Added

- **`PolyphaseResampler::max_output_len` returns the most samples that one `process` call can append.** For `input_len` input samples the value is `ceil(input_len * out_rate / in_rate)`. For equal rates it is `input_len`.
- **`PolyphaseResampler::max_flush_len` returns the most samples that one `flush` can append.** The value never exceeds `2 * latency_samples() + 1`. For equal rates it is `0`.

### Changed

- **The documentation of `Resampler` and the README state when `process` and `flush` reallocate the caller's buffer.** Both calls append to the buffer, and growing it reallocates it when its spare capacity is too small. A caller that reserves `max_output_len(n)` samples before a `process` call of `n` samples, or `max_flush_len()` samples before a `flush`, gets no allocation from the call.

### Removed

- **The `thiserror` dependency is removed.** `ResamplerError` implements `Display` and `std::error::Error` directly, with the same message text and the same traits. A default build of the crate has no dependency.

## 0.4.0 (2026-07-27)

Breaking: `process` became fallible, and a `process` call after a `flush` with
no intervening `reset` is rejected instead of silently beginning a new stream.
Output is bit-identical to 0.3.1 for every valid call sequence.

- Breaking: `Resampler::process` returns `Result<(), ResamplerError>`. Every
  call site and every external implementor of the trait must handle the
  result.
- Added `ResamplerError::ProcessAfterFlush`, returned by `process` when it is
  called on a flushed instance, in release builds as well as debug. The
  rejected call consumes no input, appends nothing to the output buffer, and
  changes no internal state; the instance stays flushed, remains usable, and
  `reset` starts the next stream. A `process` call with empty input on a
  flushed instance is rejected the same way, since invoking `process` is
  itself the claim that the stream continues. The guard applies uniformly to
  all engine paths, the identity bypass included.
- `flush` is unchanged: a repeated `flush` stays idempotent and silent, and a
  `flush` with no preceding input still appends nothing. The asymmetry is
  documented in the `Resampler` trait: a repeated `flush` restates that the
  stream has ended, while a `process` after `flush` contradicts it.
- `Debug` for `PolyphaseResampler` additionally reports the stream state
  (`fresh`, `active`, or `flushed`).

## 0.3.1 (2026-07-27)

Internal restructuring, faster construction, and faster steady-state
conversion. No API change; output is bit-identical to 0.3.0 for every input.

- Rewrote the engines' per-output tap loop as a contiguous forward dot product
  over a mirrored input-history window. The taps walk forward, the window walks
  backward, and the accumulation order is unchanged, so every output sample is
  bit-identical to 0.3.0.
- Collapsed the duplicated streaming skeletons of the exact and general engines
  into one implementation parameterised by each engine's position advance rule.
- Prototype construction evaluates half of the filter coefficients and mirrors
  the remainder, which is exact for the linear-phase symmetric filter: the
  coefficient arrays are byte-identical to full evaluation, including the sign
  of exactly zero coefficients. The half evaluation measured constructors
  1.57x to 2.07x faster across the standard rate pairs (44100 to 16000 went
  from 4.66 ms to 2.96 ms); a unit test pins the mirrored evaluation against
  an independent full evaluation bit-for-bit.
- Widened the stored input history and the phase-decomposed coefficient
  tables from f32 to f64, so each value is converted once instead of at every
  tap. Every table slot stores the f32-quantized tap widened exactly, and
  f32 to f64 widening is exact for every value, so all products and sums are
  bit-identical to 0.3.0. Measured steady-state processing time dropped by
  16 to 48 percent depending on the rate pair (a 1.2x to 1.9x throughput
  improvement) under a null-controlled paired protocol, with the
  arbitrary-ratio engine gaining the most. The history and table allocations
  double: the exact-engine tables for the 44.1 kHz family grow to between
  0.75 and 1.09 MB, the arbitrary-ratio table to about 2.4 MB, and
  construction spends a few percent more writing the doubled table.
- Added an A/B determinism harness under `tools/ab-harness`: a deterministic
  high-volume dump binary, a bit-exact comparer, and timing tools, with a
  README describing the verification procedure. The harness is a development
  tool and is excluded from the published package.
- Enabled all features for docs.rs documentation builds, so the `tracing`
  feature is active in the published documentation.

## 0.3.0 (2026-07-25)

Lifecycle and 32-bit correctness fixes, an optional tracing feature, and wider
test coverage. Valid-flow output samples are bit-identical to 0.2.0; output
changes are confined to the flush lifecycle fixes below.

- Breaking: the `error` and `resampler` modules became private. The public
  paths are the root re-exports `ResamplerError`, `PolyphaseResampler`, and
  `Resampler`.
- Breaking: `tracing` became an off-by-default cargo feature. A default build
  has no tracing dependency and the diagnostic emit sites compile to nothing.
- Fixed the flush lifecycle: `flush` drains the tail only from an active
  stream, a repeated `flush` appends nothing, and a `flush` with no preceding
  input appends nothing. A `process` after a `flush` starts a new stream,
  exactly as if `reset` had been called first, enforced in release builds.
- Fixed kernel length arithmetic on 32-bit targets: lengths are computed in
  `u64` end to end, so pathological rate pairs are rejected instead of
  wrapping. The general engine's reported latency saturates at `usize::MAX`
  for pathological ratios instead of wrapping.
- Added `ResamplerError::rates()`, returning the offending rate pair when the
  variant carries one.
- Added a manual `Debug` for `PolyphaseResampler` reporting the rates, engine
  path, and latency.
- Added a third golden vector covering the arbitrary-ratio engine, seam tests
  for both engines in both directions, a unity-gain test, and an
  engine-selection boundary test.
- Added a 32-bit (i686) CI job running the full test suite.
- The published package excludes `assets/` and `.github/`.

## 0.2.0 (2026-06-17)

- Added `tracing` diagnostics at construction, flush, and reset (an
  unconditional dependency in this version; 0.3.0 made it optional).
- Added crates.io and license badges to the README.

## 0.1.0 (2026-06-16)

- Initial release: a streaming, anti-aliased sample-rate resampler for mono
  `f32` audio. Polyphase windowed-sinc conversion with an exact rational
  engine for rate pairs with a small reduced phase count, an arbitrary-ratio
  engine with an exact-rational phase accumulator, an identity bypass at equal
  rates,
  deterministic coefficient construction (fixed evaluation order, no
  platform-dependent transcendentals), algorithmic latency reporting, and
  bit-exact golden vector tests.
