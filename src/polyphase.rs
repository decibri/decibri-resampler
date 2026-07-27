//! Polyphase resampler with constructor dispatch.
//!
//! [`PolyphaseResampler`] converts between any pair of integer-Hz sample rates.
//! The constructor reduces `out/in` to lowest terms `L/M` and selects one of
//! three internal engines:
//!
//! - identity passthrough when `in == out`;
//! - the exact rational engine when the phase count `L` is small enough
//!   ([`MAX_EXACT_PHASES`]): `L` polyphase phases, exact rational stepping, no
//!   interpolation;
//! - the arbitrary-ratio general engine otherwise: a fixed [`GENERAL_PHASES`]
//!   oversampled prototype with an exact-rational fixed-point phase accumulator
//!   and linear interpolation between adjacent phases.
//!
//! All three share the unit-2 push-and-drain streaming discipline (a fixed-size
//! mirrored input-history buffer, outputs emitted as their newest tap arrives),
//! so chunk boundaries are invisible in the output for every engine.

use crate::kernel;
use crate::resampler::Resampler;
use crate::ResamplerError;

// Diagnostics shim: with the `tracing` feature enabled the emit sites below
// forward to `tracing`; without it they expand to nothing and the crate has no
// tracing dependency. The macro definitions keep the call sites identical in
// both configurations.
#[cfg(feature = "tracing")]
use tracing::{debug, warn};

#[cfg(not(feature = "tracing"))]
macro_rules! debug {
    ($($arg:tt)*) => {};
}
#[cfg(not(feature = "tracing"))]
macro_rules! warn {
    ($($arg:tt)*) => {};
}

/// Phases the arbitrary-ratio general engine oversamples its prototype to.
const GENERAL_PHASES: usize = 512;

/// Largest reduced phase count `L` the exact engine handles; above this the
/// general engine is used.
///
/// The exact table is `L * tpp` f64 values and grows linearly with `L`; the
/// general table is fixed at `GENERAL_PHASES * tpp`. Every common audio rate
/// reduces to `L <= 640` when converting to 16 kHz or 48 kHz (the largest is
/// 11025, with `L = 640`), so 1024 routes all of them to the exact engine with
/// margin while keeping the exact table the same order of size as the general
/// table (about 1.26x at `L = 1024`). Only genuinely large-`L` rates (oddball
/// or pathological integer rates, whose exact table would be many megabytes)
/// fall through to the bounded general engine.
const MAX_EXACT_PHASES: usize = 1024;

/// Maximum supported windowed-sinc prototype length, in taps. Construction
/// rejects a rate pair whose prototype would exceed this length.
///
/// The cap bounds everything downstream that scales with the prototype: the
/// phase-decomposed coefficient table holds at most about this many f64 values
/// (roughly 32 MiB) plus one partial row of zero padding, construction work is
/// linear in it, and the input-history buffer and per-output tap loop are
/// bounded by `tpp = N / L`, which cannot exceed it.
const MAX_FILTER_TAPS: usize = 1 << 22;

/// Greatest common divisor (Euclid).
fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

// ===== Shared streaming skeleton ============================================

/// Per-engine numerical core driven by [`Skeleton`]. Given the contiguous
/// input-history window for the current output (oldest..newest, `tpp` values),
/// `step` computes one output sample and advances the core's own phase state,
/// returning the sample and how many input samples `input_base` moves by.
trait Core {
    fn step(&mut self, window: &[f64]) -> (f32, u64);
    fn reset(&mut self);
}

/// Shared push-and-drain streaming skeleton. It owns the input history and
/// the output cadence (which input index each output lands on); the core only
/// ever sees a contiguous window slice.
///
/// The history is mirrored: `hist` is `2 * tpp` long, each sample is written
/// at `pos` and `pos + tpp`, and `pos` advances mod `tpp`, so the `tpp` newest
/// samples are always contiguous as `hist[pos + 1 .. pos + 1 + tpp]`
/// (oldest..newest) and no wrap arithmetic reaches the cores.
///
/// The history stores each `f32` input sample widened once to `f64` at push.
/// Widening is exact for every `f32` value (normals, denormals, signed
/// zeros), so the stored value is bit-identical to the per-tap `as f64`
/// conversion it replaces; a sample is pushed once and read `tpp` times.
struct Skeleton<C> {
    core: C,
    tpp: usize,
    hist: Vec<f64>,
    pos: usize,
    /// Absolute input index of the newest tap the next output needs.
    input_base: u64,
    next_in: u64,
    latency: usize,
}

impl<C: Core> Skeleton<C> {
    fn push_and_drain(&mut self, sample: f32, output: &mut Vec<f32>) {
        self.pos = (self.pos + 1) % self.tpp;
        let wide = f64::from(sample);
        self.hist[self.pos] = wide;
        self.hist[self.pos + self.tpp] = wide;
        let idx = self.next_in;
        self.next_in += 1;

        while self.input_base == idx {
            let window = &self.hist[self.pos + 1..self.pos + 1 + self.tpp];
            let (y, advance) = self.core.step(window);
            output.push(y);
            self.input_base += advance;
        }
    }

    fn process(&mut self, input: &[f32], output: &mut Vec<f32>) {
        for &sample in input {
            self.push_and_drain(sample, output);
        }
    }

    fn flush(&mut self, output: &mut Vec<f32>) {
        for _ in 0..(self.tpp - 1) {
            self.push_and_drain(0.0, output);
        }
    }

    fn reset(&mut self) {
        self.hist.fill(0.0);
        self.pos = self.tpp - 1;
        self.input_base = 0;
        self.next_in = 0;
        self.core.reset();
    }
}

// ===== Exact rational engine ================================================

/// Exact rational `L/M` polyphase core: `L` phases, `M` decimation, exact
/// integer phase stepping, no interpolation.
struct ExactCore {
    l: usize,
    m: usize,
    table: Vec<f64>,
    phase: usize,
}

impl Core for ExactCore {
    fn step(&mut self, window: &[f64]) -> (f32, u64) {
        let tpp = window.len();
        let base = self.phase * tpp;
        let taps = &self.table[base..base + tpp];
        let mut acc = 0.0_f64;
        for j in 0..tpp {
            acc += taps[j] * window[tpp - 1 - j];
        }
        let y = acc as f32;

        self.phase += self.m;
        let advance = (self.phase / self.l) as u64;
        self.phase %= self.l;
        (y, advance)
    }

    fn reset(&mut self) {
        self.phase = 0;
    }
}

type ExactEngine = Skeleton<ExactCore>;

impl Skeleton<ExactCore> {
    fn new(in_rate: u32, out_rate: u32, l: usize, m: usize) -> Self {
        let proto =
            kernel::build_prototype(in_rate, out_rate, m as u32, kernel::DESIGN_STOPBAND_DB);
        let n = proto.num_taps;
        let tpp = n.div_ceil(l);

        // Decompose into L phases: phase p, tap j is h[p + L*j], scaled by L for
        // unity passband gain. Indices at or past N are the zero padding. Each
        // slot stores the f32-quantized tap widened back to f64: the `as f32`
        // narrowing fixes the tap value, and widening is exact, so the stored
        // f64 is bit-identical to converting that f32 at every use and the
        // accumulated sum cannot move. The f32 round trip is load-bearing;
        // storing the unquantized f64 product would change output bits.
        let l_f = l as f64;
        let mut table = vec![0.0_f64; l * tpp];
        for (p, row) in table.chunks_exact_mut(tpp).enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                let idx = p + l * j;
                if idx < n {
                    *slot = f64::from((proto.coeffs[idx] * l_f) as f32);
                }
            }
        }

        Self {
            core: ExactCore {
                l,
                m,
                table,
                phase: 0,
            },
            tpp,
            hist: vec![0.0_f64; 2 * tpp],
            pos: tpp - 1,
            input_base: 0,
            next_in: 0,
            latency: proto.group_delay_out,
        }
    }
}

// ===== Arbitrary-ratio general engine =======================================

/// Arbitrary-ratio core: a `GENERAL_PHASES`-phase oversampled prototype with
/// an exact-rational fixed-point phase accumulator and linear interpolation
/// between adjacent phases.
struct GeneralCore {
    in_rate: u64,
    out_rate: u64,
    phases: usize,
    table: Vec<f64>,
    /// Sub-sample position numerator over `out_rate`, in `0..out_rate`.
    rem: u64,
}

impl Core for GeneralCore {
    fn step(&mut self, window: &[f64]) -> (f32, u64) {
        // Sub-sample position from the current remainder, by exact integer
        // math: phase = floor(rem*P / out), eta = (rem*P mod out) / out.
        let rp = self.rem * self.phases as u64;
        let phase = (rp / self.out_rate) as usize;
        let eta = (rp % self.out_rate) as f64 / self.out_rate as f64;

        let tpp = window.len();
        // The current phase's taps, and the next phase's for interpolation. The
        // wrap test (top phase interpolates toward phase 0 of the next input
        // sample, tap j+1) is invariant over the tap loop, so it is decided
        // once here and each branch holds its two tap slices; the per-tap
        // arithmetic and accumulation order are identical in both branches.
        let taps_p = &self.table[phase * tpp..(phase + 1) * tpp];
        let wrap = phase + 1 == self.phases;

        let mut acc = 0.0_f64;
        if wrap {
            let taps_next = &self.table[0..tpp];
            let coef = |j: usize| -> f64 {
                let a = taps_p[j];
                let b = if j + 1 < tpp { taps_next[j + 1] } else { 0.0 };
                a + eta * (b - a)
            };
            for j in 0..tpp {
                acc += coef(j) * window[tpp - 1 - j];
            }
        } else {
            let taps_next = &self.table[(phase + 1) * tpp..(phase + 2) * tpp];
            let coef = |j: usize| -> f64 {
                let a = taps_p[j];
                let b = taps_next[j];
                a + eta * (b - a)
            };
            for j in 0..tpp {
                acc += coef(j) * window[tpp - 1 - j];
            }
        }
        let y = acc as f32;

        // Advance the input position by exactly in/out (Bresenham).
        self.rem += self.in_rate;
        let advance = self.rem / self.out_rate;
        self.rem %= self.out_rate;
        (y, advance)
    }

    fn reset(&mut self) {
        self.rem = 0;
    }
}

type GeneralEngine = Skeleton<GeneralCore>;

impl Skeleton<GeneralCore> {
    fn new(in_rate: u32, out_rate: u32) -> Self {
        let phases = GENERAL_PHASES;
        let (coeffs, n) = kernel::build_oversampled_prototype(
            in_rate,
            out_rate,
            phases,
            kernel::DESIGN_STOPBAND_DB,
        );
        let tpp = n.div_ceil(phases);

        // Phase p, tap j is h[p + phases*j], scaled by `phases` for unity gain.
        // As in the exact engine, each slot stores the f32-quantized tap
        // widened back to f64; the f32 round trip is load-bearing for
        // bit-identical output.
        let scale = phases as f64;
        let mut table = vec![0.0_f64; phases * tpp];
        for (p, row) in table.chunks_exact_mut(tpp).enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                let idx = p + phases * j;
                if idx < n {
                    *slot = f64::from((coeffs[idx] * scale) as f32);
                }
            }
        }

        // Impulse response peak (group delay) at output index
        // round((N-1) * out / (2 * phases * in)), since y[n] = h(n*in/out) and h
        // peaks at its center (N-1)/(2*phases) input samples. The narrowing
        // saturates: a pathological ratio (out/in beyond roughly 4e7) constructs
        // with a latency past a 32-bit usize, and the reported value must clamp
        // to usize::MAX rather than wrap to a meaningless one.
        let num = (n as u64 - 1) * u64::from(out_rate);
        let den = 2 * phases as u64 * u64::from(in_rate);
        let latency = usize::try_from((num + den / 2) / den).unwrap_or(usize::MAX);

        Self {
            core: GeneralCore {
                in_rate: u64::from(in_rate),
                out_rate: u64::from(out_rate),
                phases,
                table,
                rem: 0,
            },
            tpp,
            hist: vec![0.0_f64; 2 * tpp],
            pos: tpp - 1,
            input_base: 0,
            next_in: 0,
            latency,
        }
    }
}

// ===== Public resampler with dispatch =======================================

enum Engine {
    Identity,
    Exact(ExactEngine),
    General(GeneralEngine),
}

/// Streaming lifecycle of a [`PolyphaseResampler`], enforced in every build.
///
/// `Fresh` (no samples since construction or the last reset) moves to `Active`
/// on the first non-empty [`process`](Resampler::process). A
/// [`flush`](Resampler::flush) drains the tail only from `Active` and always
/// lands in `Flushed`, so a flush with no preceding input appends nothing and
/// a repeated flush is idempotent. A `process` in `Flushed` is rejected with
/// [`ResamplerError::ProcessAfterFlush`] before it touches the engine, so the
/// drained state can never leak into later output and the mis-sequenced call
/// is reported instead of silently starting a new stream. Only
/// [`reset`](Resampler::reset) leaves `Flushed`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamState {
    Fresh,
    Active,
    Flushed,
}

/// A streaming sample-rate resampler.
///
/// Construct it with [`PolyphaseResampler::new`] for an input and output rate,
/// then drive it through the [`Resampler`] trait.
///
/// ```
/// use decibri_resampler::{PolyphaseResampler, Resampler};
///
/// let mut resampler = PolyphaseResampler::new(48_000, 16_000).unwrap();
/// let mut output = Vec::new();
/// resampler.process(&[0.0_f32; 480], &mut output).unwrap();
/// resampler.flush(&mut output);
/// assert!(!output.is_empty());
/// ```
pub struct PolyphaseResampler {
    engine: Engine,
    in_rate: u32,
    out_rate: u32,
    state: StreamState,
}

impl std::fmt::Debug for PolyphaseResampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PolyphaseResampler")
            .field("in_rate", &self.in_rate)
            .field("out_rate", &self.out_rate)
            .field("engine", &self.engine_path())
            .field("latency_samples", &self.latency_samples())
            .field("stream", &self.stream_label())
            .finish_non_exhaustive()
    }
}

impl PolyphaseResampler {
    /// Creates a resampler converting from `in_rate` to `out_rate` (both in Hz).
    ///
    /// Returns [`ResamplerError::ZeroSampleRate`] if either rate is zero, and
    /// [`ResamplerError::RatePairUnsupported`] if the pair's anti-aliasing
    /// prototype would exceed the crate's maximum supported filter length
    /// (reachable only for pathological integer rates, never for real audio
    /// rates). The rate pair is fixed for the lifetime of the instance.
    pub fn new(in_rate: u32, out_rate: u32) -> Result<Self, ResamplerError> {
        if in_rate == 0 || out_rate == 0 {
            warn!(
                in_rate = in_rate,
                out_rate = out_rate,
                error = "zero_sample_rate",
                "rejected resampler construction"
            );
            return Err(ResamplerError::ZeroSampleRate);
        }

        if in_rate == out_rate {
            debug!(
                in_rate = in_rate,
                out_rate = out_rate,
                path = "identity",
                latency_samples = 0,
                "constructed resampler"
            );
            return Ok(Self {
                engine: Engine::Identity,
                in_rate,
                out_rate,
                state: StreamState::Fresh,
            });
        }

        let g = gcd(out_rate, in_rate);
        let l = (out_rate / g) as usize;
        let m = (in_rate / g) as usize;

        // Reject a rate pair whose prototype would exceed the maximum supported
        // length, computed for the engine dispatch selects, before building or
        // allocating anything.
        let use_exact = l <= MAX_EXACT_PHASES;
        let taps = if use_exact {
            kernel::exact_prototype_len(in_rate, out_rate, m as u32, kernel::DESIGN_STOPBAND_DB)
        } else {
            kernel::general_prototype_len(
                in_rate,
                out_rate,
                GENERAL_PHASES,
                kernel::DESIGN_STOPBAND_DB,
            )
        };
        if taps > MAX_FILTER_TAPS as u64 {
            warn!(
                in_rate = in_rate,
                out_rate = out_rate,
                taps = taps,
                max = MAX_FILTER_TAPS,
                error = "rate_pair_unsupported",
                "rejected resampler construction"
            );
            return Err(ResamplerError::RatePairUnsupported { in_rate, out_rate });
        }

        let engine = if use_exact {
            Engine::Exact(ExactEngine::new(in_rate, out_rate, l, m))
        } else {
            Engine::General(GeneralEngine::new(in_rate, out_rate))
        };
        let resampler = Self {
            engine,
            in_rate,
            out_rate,
            state: StreamState::Fresh,
        };
        debug!(
            in_rate = in_rate,
            out_rate = out_rate,
            path = if use_exact { "exact" } else { "general" },
            l = l,
            m = m,
            latency_samples = resampler.latency_samples(),
            "constructed resampler"
        );
        Ok(resampler)
    }

    /// Engine path label for diagnostics: `"identity"`, `"exact"`, or
    /// `"general"`. Metadata only; never carries sample data.
    fn engine_path(&self) -> &'static str {
        match &self.engine {
            Engine::Identity => "identity",
            Engine::Exact(_) => "exact",
            Engine::General(_) => "general",
        }
    }

    /// Stream-state label for diagnostics: `"fresh"`, `"active"`, or
    /// `"flushed"`. The state governs whether `process` is accepted, so it is
    /// observable behaviour and `Debug` reports it.
    fn stream_label(&self) -> &'static str {
        match self.state {
            StreamState::Fresh => "fresh",
            StreamState::Active => "active",
            StreamState::Flushed => "flushed",
        }
    }

    #[cfg(test)]
    fn new_forced_general(in_rate: u32, out_rate: u32) -> Self {
        Self {
            engine: Engine::General(GeneralEngine::new(in_rate, out_rate)),
            in_rate,
            out_rate,
            state: StreamState::Fresh,
        }
    }

    #[cfg(test)]
    fn engine_kind(&self) -> EngineKind {
        match self.engine {
            Engine::Identity => EngineKind::Identity,
            Engine::Exact(_) => EngineKind::Exact,
            Engine::General(_) => EngineKind::General,
        }
    }

    #[cfg(test)]
    fn as_exact(&self) -> &ExactEngine {
        match &self.engine {
            Engine::Exact(e) => e,
            _ => panic!("expected the exact engine"),
        }
    }

    #[cfg(test)]
    fn as_general(&self) -> &GeneralEngine {
        match &self.engine {
            Engine::General(e) => e,
            _ => panic!("expected the general engine"),
        }
    }
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
enum EngineKind {
    Identity,
    Exact,
    General,
}

impl Resampler for PolyphaseResampler {
    fn process(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<(), ResamplerError> {
        // A flush ended the stream, so a process call contradicts it and is
        // rejected whole before touching the engine: no input consumed,
        // nothing appended, no state changed. The guard is ordinary release
        // code, not a debug assertion, and it fires for empty input too,
        // since invoking process is itself the claim the stream continues.
        // Deliberately no tracing emit here: the instance stays Flushed, so a
        // caller ignoring the Result in a loop would emit unbounded identical
        // warnings; the must-use Result is the signal.
        if self.state == StreamState::Flushed {
            return Err(ResamplerError::ProcessAfterFlush);
        }
        if !input.is_empty() {
            self.state = StreamState::Active;
        }
        match &mut self.engine {
            Engine::Identity => output.extend_from_slice(input),
            Engine::Exact(e) => e.process(input, output),
            Engine::General(e) => e.process(input, output),
        }
        Ok(())
    }

    fn flush(&mut self, output: &mut Vec<f32>) {
        #[cfg(feature = "tracing")]
        let before = output.len();
        // Drain only from Active: a flush with no preceding input appends
        // nothing, and a repeated flush is idempotent.
        if self.state == StreamState::Active {
            match &mut self.engine {
                Engine::Identity => {}
                Engine::Exact(e) => e.flush(output),
                Engine::General(e) => e.flush(output),
            }
        }
        self.state = StreamState::Flushed;
        debug!(tail = output.len() - before, "flushed resampler tail");
    }

    fn latency_samples(&self) -> usize {
        match &self.engine {
            Engine::Identity => 0,
            Engine::Exact(e) => e.latency,
            Engine::General(e) => e.latency,
        }
    }

    fn is_identity(&self) -> bool {
        matches!(self.engine, Engine::Identity)
    }

    fn reset(&mut self) {
        match &mut self.engine {
            Engine::Identity => {}
            Engine::Exact(e) => e.reset(),
            Engine::General(e) => e.reset(),
        }
        self.state = StreamState::Fresh;
        debug!(path = self.engine_path(), "reset resampler state");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    // Deterministic broadband test signal in [-1, 1) from an LCG.
    fn signal(n: usize) -> Vec<f32> {
        let mut state = 0x1234_5678_u32;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn sine(freq: f64, rate: f64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (2.0 * PI * freq * i as f64 / rate).sin() as f32)
            .collect()
    }

    // Hann-windowed single-bin DFT amplitude of the tone at `freq`. Magnitude
    // only, so it is invariant to the sub-sample phase difference between two
    // filter designs.
    fn tone_amplitude(samples: &[f32], freq: f64, rate: f64) -> f64 {
        let m = samples.len();
        let w = 2.0 * PI * freq / rate;
        let denom = m as f64 - 1.0;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let mut wsum = 0.0_f64;
        for (n, &s) in samples.iter().enumerate() {
            let hann = 0.5 - 0.5 * (2.0 * PI * n as f64 / denom).cos();
            let ph = w * n as f64;
            wsum += hann;
            re += hann * s as f64 * ph.cos();
            im -= hann * s as f64 * ph.sin();
        }
        2.0 * (re * re + im * im).sqrt() / wsum
    }

    fn collect_single(in_rate: u32, out_rate: u32, input: &[f32]) -> Vec<f32> {
        let mut r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
        let mut out = Vec::new();
        r.process(input, &mut out).unwrap();
        r.flush(&mut out);
        out
    }

    fn collect_chunked(in_rate: u32, out_rate: u32, input: &[f32], sizes: &[usize]) -> Vec<f32> {
        let mut r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
        let mut out = Vec::new();
        let mut i = 0usize;
        let mut s = 0usize;
        while i < input.len() {
            let size = sizes[s % sizes.len()];
            s += 1;
            if size == 0 {
                r.process(&[], &mut out).unwrap();
                continue;
            }
            let end = (i + size).min(input.len());
            r.process(&input[i..end], &mut out).unwrap();
            i = end;
        }
        r.flush(&mut out);
        out
    }

    fn assert_bit_identical(a: &[f32], b: &[f32], context: &str) {
        assert_eq!(a.len(), b.len(), "length mismatch: {context}");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "sample {i} differs: {context}");
        }
    }

    fn argmax_abs(samples: &[f32]) -> usize {
        let mut peak_idx = 0usize;
        let mut peak_val = f32::MIN;
        for (idx, &v) in samples.iter().enumerate() {
            if v.abs() > peak_val {
                peak_val = v.abs();
                peak_idx = idx;
            }
        }
        peak_idx
    }

    #[test]
    fn zero_rate_is_rejected() {
        assert!(matches!(
            PolyphaseResampler::new(0, 16000),
            Err(ResamplerError::ZeroSampleRate)
        ));
        assert!(matches!(
            PolyphaseResampler::new(48000, 0),
            Err(ResamplerError::ZeroSampleRate)
        ));
    }

    #[test]
    fn extreme_rate_pair_is_rejected() {
        // 4_000_000_001 -> 16_000 is coprime, routing to the general engine whose
        // prototype would far exceed MAX_FILTER_TAPS. The guard returns the error
        // before any prototype is built or table allocated.
        assert!(matches!(
            PolyphaseResampler::new(4_000_000_001, 16_000),
            Err(ResamplerError::RatePairUnsupported {
                in_rate: 4_000_000_001,
                out_rate: 16_000,
            })
        ));
    }

    #[test]
    fn overflowing_length_arithmetic_is_rejected() {
        // 3_000_000_001 -> 1000 is coprime and reduces to L = 1000, M =
        // 3_000_000_001, routing to the exact engine's length computation,
        // where 2 * M alone exceeds usize::MAX on a 32-bit target. The length
        // arithmetic runs in u64, so on every target the pair is cleanly
        // rejected against the tap cap instead of wrapping (which could accept
        // the pair with a degenerate length and NaN coefficients).
        assert!(matches!(
            PolyphaseResampler::new(3_000_000_001, 1000),
            Err(ResamplerError::RatePairUnsupported {
                in_rate: 3_000_000_001,
                out_rate: 1000,
            })
        ));
    }

    #[test]
    fn cap_boundary_is_enforced() {
        // 316_800_000 -> 16_000 reduces to L=1, M=19_800 with a 4_197_601-tap
        // prototype, just over MAX_FILTER_TAPS: rejected before allocation.
        assert!(matches!(
            PolyphaseResampler::new(316_800_000, 16_000),
            Err(ResamplerError::RatePairUnsupported { .. })
        ));
        // 288_000_000 -> 16_000 reduces to L=1, M=18_000 with a 3_816_001-tap
        // prototype, just under the cap: constructs.
        assert!(PolyphaseResampler::new(288_000_000, 16_000).is_ok());
    }

    #[test]
    fn real_rates_construct() {
        // Every real rate is far under the cap and constructs; the guard rejects
        // only pathological pairs.
        for &(i, o) in &[
            (48_000u32, 16_000u32),
            (44_100, 16_000),
            (8_000, 16_000),
            (16_000, 48_000),
            (96_000, 16_000),
            (768_000, 16_000),
            (11_025, 16_000),
            (44_101, 16_000), // general path
        ] {
            assert!(
                PolyphaseResampler::new(i, o).is_ok(),
                "{i}->{o} must construct"
            );
        }
    }

    #[test]
    fn process_after_flush_then_reset_is_ok() {
        // The documented flow process -> flush -> reset -> process restarts the
        // stream cleanly.
        let input = signal(500);
        let mut r = PolyphaseResampler::new(48000, 16000).unwrap();
        let mut a = Vec::new();
        r.process(&input, &mut a).unwrap();
        r.flush(&mut a);
        r.reset();
        let mut b = Vec::new();
        r.process(&input, &mut b).unwrap();
        r.flush(&mut b);
        assert!(!b.is_empty());
    }

    #[test]
    fn process_after_flush_is_rejected_until_reset() {
        // The guard is uniform across all three engines, identity included: a
        // consumer must get the same contract at every rate pair. This test
        // must pass under cargo test --release (CI runs it there): a
        // debug-assertion implementation of the guard would abort this test
        // in debug builds and let the calls succeed in release builds, so
        // only the release run proves the error consumers actually get.
        let input = signal(1500);
        for &(in_rate, out_rate) in &[
            (48000u32, 16000u32), // exact
            (44101u32, 16000u32), // general
            (16000u32, 16000u32), // identity
        ] {
            let mut r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
            let mut out = Vec::new();
            r.process(&input, &mut out).unwrap();
            r.flush(&mut out);
            let flushed_len = out.len();

            // Rejected whole, for non-empty and empty input alike: nothing
            // is appended and the instance stays flushed.
            assert!(
                matches!(
                    r.process(&input, &mut out),
                    Err(ResamplerError::ProcessAfterFlush)
                ),
                "{in_rate}->{out_rate}: process after flush must be rejected"
            );
            assert!(
                matches!(
                    r.process(&[], &mut out),
                    Err(ResamplerError::ProcessAfterFlush)
                ),
                "{in_rate}->{out_rate}: empty process after flush must be rejected"
            );
            assert_eq!(
                out.len(),
                flushed_len,
                "{in_rate}->{out_rate}: rejected calls must append nothing"
            );
            let s = format!("{r:?}");
            assert!(
                s.contains("stream: \"flushed\""),
                "{in_rate}->{out_rate}: instance must stay flushed, debug: {s}"
            );

            // Not poisoned: flush stays idempotent and silent after the
            // rejections.
            r.flush(&mut out);
            assert_eq!(
                out.len(),
                flushed_len,
                "{in_rate}->{out_rate}: flush after a rejection must append nothing"
            );

            // reset clears the condition, and the next stream matches a
            // fresh instance bit-for-bit, which also proves the rejected
            // calls fed nothing into the filter state.
            r.reset();
            let mut b = Vec::new();
            r.process(&input, &mut b).unwrap();
            r.flush(&mut b);
            let fresh = collect_single(in_rate, out_rate, &input);
            assert_bit_identical(
                &b,
                &fresh,
                &format!("{in_rate}->{out_rate}: post-rejection reset stream vs fresh instance"),
            );
        }
    }

    #[test]
    fn process_after_never_fed_flush_is_rejected() {
        // A flush on a fresh instance still states end of stream, so the
        // strictness is uniform: process afterwards is rejected until reset.
        let mut r = PolyphaseResampler::new(48000, 16000).unwrap();
        let mut out = Vec::new();
        r.flush(&mut out);
        assert!(out.is_empty(), "never-fed flush must append nothing");
        assert!(matches!(
            r.process(&signal(10), &mut out),
            Err(ResamplerError::ProcessAfterFlush)
        ));
        r.reset();
        r.process(&signal(10), &mut out).unwrap();
    }

    #[test]
    fn flush_is_idempotent() {
        // A second flush without intervening input must append nothing, for
        // both engines and for identity.
        for &(in_rate, out_rate) in &[
            (48000u32, 16000u32),
            (44101u32, 16000u32),
            (16000u32, 16000u32),
        ] {
            let input = signal(500);
            let mut r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
            let mut out = Vec::new();
            r.process(&input, &mut out).unwrap();
            r.flush(&mut out);
            let after_first = out.len();
            r.flush(&mut out);
            assert_eq!(
                out.len(),
                after_first,
                "{in_rate}->{out_rate}: second flush must append nothing"
            );
        }
    }

    #[test]
    fn flush_without_input_appends_nothing() {
        // A flush on an instance that processed no samples (no process call,
        // or only empty ones) must not emit a tail of zeros, for both engines.
        for &(in_rate, out_rate) in &[(48000u32, 16000u32), (44101u32, 16000u32)] {
            let mut r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
            let mut out = Vec::new();
            r.flush(&mut out);
            assert!(
                out.is_empty(),
                "{in_rate}->{out_rate}: flush before any input must append nothing"
            );

            let mut r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
            let mut out = Vec::new();
            r.process(&[], &mut out).unwrap();
            r.flush(&mut out);
            assert!(
                out.is_empty(),
                "{in_rate}->{out_rate}: flush after only empty input must append nothing"
            );

            // After a reset the suppression applies again.
            let mut r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
            let mut out = Vec::new();
            r.process(&signal(100), &mut out).unwrap();
            r.flush(&mut out);
            r.reset();
            let len = out.len();
            r.flush(&mut out);
            assert_eq!(
                out.len(),
                len,
                "{in_rate}->{out_rate}: flush after reset with no input must append nothing"
            );

            // An empty process on a flushed instance is rejected like any
            // other, so the following flush must still append nothing.
            let mut r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
            let mut out = Vec::new();
            r.process(&signal(100), &mut out).unwrap();
            r.flush(&mut out);
            let len = out.len();
            assert!(matches!(
                r.process(&[], &mut out),
                Err(ResamplerError::ProcessAfterFlush)
            ));
            r.flush(&mut out);
            assert_eq!(
                out.len(),
                len,
                "{in_rate}->{out_rate}: flush after a rejected post-flush process must append nothing"
            );
        }
    }

    #[test]
    fn chunk_seam_bit_invariance() {
        let strategies: &[&[usize]] = &[
            &[1],
            &[2],
            &[3],
            &[7],
            &[13],
            &[64],
            &[100],
            &[0, 1, 5, 0, 13, 64, 2, 0, 128, 3, 7],
        ];
        // Includes 44101 -> 16000, which routes to the general engine, and the
        // upsampling pairs 16000 -> 48000 (exact) and 16000 -> 44101 (general),
        // which pin the multiple-outputs-per-input branch across seams.
        for &(in_rate, out_rate) in &[
            (48000u32, 16000u32),
            (44100u32, 16000u32),
            (44101u32, 16000u32),
            (16000u32, 48000u32),
            (16000u32, 44101u32),
        ] {
            let input = signal(6000);
            let single = collect_single(in_rate, out_rate, &input);
            for sizes in strategies {
                let chunked = collect_chunked(in_rate, out_rate, &input, sizes);
                assert_bit_identical(
                    &single,
                    &chunked,
                    &format!("{in_rate}->{out_rate} chunks {sizes:?}"),
                );
            }
            println!(
                "chunk-seam {in_rate}->{out_rate}: {} outputs, bit-identical across {} chunkings",
                single.len(),
                strategies.len()
            );
        }
    }

    #[test]
    fn identity_is_byte_identical_passthrough() {
        let mut r = PolyphaseResampler::new(16000, 16000).unwrap();
        assert!(r.is_identity());
        assert_eq!(r.latency_samples(), 0);
        let input = signal(500);
        let mut out = Vec::new();
        r.process(&input, &mut out).unwrap();
        let after_process = out.len();
        r.flush(&mut out);
        assert_eq!(
            out.len(),
            after_process,
            "flush must append nothing for identity"
        );
        assert_bit_identical(&out, &input, "identity passthrough");
    }

    #[test]
    fn l1_matches_direct_reference() {
        // 48k->16k is L=1, M=3: input_base = 3n, phase always 0.
        let input = signal(2000);
        let mut r = PolyphaseResampler::new(48000, 16000).unwrap();
        let mut out = Vec::new();
        r.process(&input, &mut out).unwrap();
        r.flush(&mut out);

        // Independent reference using the engine's own phase-0 taps.
        let ex = r.as_exact();
        let tpp = ex.tpp;
        let m = ex.core.m as i64;
        let taps = &ex.core.table[0..tpp];
        let k = input.len() as i64;
        let max_base = k - 1 + (tpp as i64 - 1);
        let mut reference = Vec::new();
        let mut n = 0i64;
        loop {
            let base = n * m;
            if base > max_base {
                break;
            }
            let mut acc = 0.0_f64;
            for (j, &tap) in taps.iter().enumerate() {
                let xi = base - j as i64;
                let xv = if xi >= 0 && (xi as usize) < input.len() {
                    input[xi as usize]
                } else {
                    0.0
                };
                acc += tap * xv as f64;
            }
            reference.push(acc as f32);
            n += 1;
        }

        assert_bit_identical(&out, &reference, "L=1 vs direct reference");
        println!(
            "L=1 48k->16k: {} outputs match an independent direct dot-product reference bit-for-bit",
            out.len()
        );
    }

    #[test]
    fn l_gt_1_matches_closed_form_reference() {
        // 44100 -> 16000 reduces to L=160, M=441. The streaming engine derives
        // (input_base, phase) incrementally (phase += M; input_base += phase/L;
        // phase %= L). This reference derives them in closed form from n*M:
        // input_base = (n*M)/L, phase = (n*M)%L, which is the rational-resampling
        // definition. Matching the two proves the incremental phase stepping and
        // the ring cursor against the definition, which a golden vector cannot.
        let input = signal(2000);
        let mut r = PolyphaseResampler::new(44100, 16000).unwrap();
        let mut out = Vec::new();
        r.process(&input, &mut out).unwrap();
        r.flush(&mut out);

        // Convolve the engine's own phase taps in its newest-tap-first order so
        // the comparison isolates the indexing and stepping, not the coefficients.
        let ex = r.as_exact();
        let l = ex.core.l as u64;
        let m = ex.core.m as u64;
        let tpp = ex.tpp;
        let table = &ex.core.table;

        let k = input.len() as i64;
        let max_base = k - 1 + (tpp as i64 - 1);
        let mut reference = Vec::new();
        let mut n: u64 = 0;
        loop {
            let acc_idx = n * m;
            let input_base = (acc_idx / l) as i64;
            if input_base > max_base {
                break;
            }
            let phase = (acc_idx % l) as usize;
            let taps = &table[phase * tpp..phase * tpp + tpp];
            let mut acc = 0.0_f64;
            for (j, &tap) in taps.iter().enumerate() {
                let xi = input_base - j as i64;
                let xv = if xi >= 0 && (xi as usize) < input.len() {
                    input[xi as usize]
                } else {
                    0.0
                };
                acc += tap * xv as f64;
            }
            reference.push(acc as f32);
            n += 1;
        }

        assert_bit_identical(&out, &reference, "L>1 vs closed-form polyphase reference");
        println!(
            "L=160 44100->16000: {} outputs match an independent closed-form polyphase reference bit-for-bit",
            out.len()
        );
    }

    #[test]
    fn latency_matches_group_delay() {
        assert_eq!(
            PolyphaseResampler::new(48000, 16000)
                .unwrap()
                .latency_samples(),
            106
        );
        assert_eq!(
            PolyphaseResampler::new(44100, 16000)
                .unwrap()
                .latency_samples(),
            106
        );
    }

    #[test]
    fn flush_recovers_the_tail() {
        let input = signal(3000);
        let mut r = PolyphaseResampler::new(48000, 16000).unwrap();
        let tail = r.as_exact().tpp - 1;
        let mut before = Vec::new();
        r.process(&input, &mut before).unwrap();
        let after_process = before.len();
        r.flush(&mut before);
        let total = before.len();
        assert!(
            total > after_process,
            "flush must emit the held tail (process {after_process}, total {total})"
        );
        let bare = input.len() * 16000 / 48000;
        assert!(
            total >= bare,
            "total {total} below bare resampled count {bare}"
        );
        println!(
            "flush 48k->16k: {} from process, {} after flush (+{} tail), tap-span tail = {}",
            after_process,
            total,
            total - after_process,
            tail
        );
    }

    #[test]
    fn reset_reproduces_fresh_output() {
        let input = signal(1500);
        let mut r = PolyphaseResampler::new(48000, 16000).unwrap();
        let mut a = Vec::new();
        r.process(&input, &mut a).unwrap();
        r.flush(&mut a);
        r.reset();
        let mut b = Vec::new();
        r.process(&input, &mut b).unwrap();
        r.flush(&mut b);
        assert_bit_identical(&a, &b, "reset vs fresh");

        let fresh = collect_single(48000, 16000, &input);
        assert_bit_identical(&a, &fresh, "reset vs new instance");
    }

    #[test]
    fn no_steady_state_reallocation() {
        let mut r = PolyphaseResampler::new(48000, 16000).unwrap();
        let ring_cap = r.as_exact().hist.capacity();
        let table_cap = r.as_exact().core.table.capacity();
        let input = signal(64);
        let mut out = Vec::with_capacity(1 << 20);
        for _ in 0..1000 {
            r.process(&input, &mut out).unwrap();
        }
        r.flush(&mut out);
        assert_eq!(
            r.as_exact().hist.capacity(),
            ring_cap,
            "hist must not reallocate"
        );
        assert_eq!(
            r.as_exact().core.table.capacity(),
            table_cap,
            "table must not reallocate"
        );
    }

    #[test]
    fn empty_input_is_a_no_op() {
        let mut r = PolyphaseResampler::new(48000, 16000).unwrap();
        let mut out = Vec::new();
        r.process(&[], &mut out).unwrap();
        assert!(out.is_empty());

        let mut id = PolyphaseResampler::new(16000, 16000).unwrap();
        let mut out2 = Vec::new();
        id.process(&[], &mut out2).unwrap();
        assert!(out2.is_empty());
    }

    // ---- Unit 3: dispatch and the general engine ---------------------------

    #[test]
    fn dispatch_selects_the_right_engine() {
        assert_eq!(
            PolyphaseResampler::new(16000, 16000).unwrap().engine_kind(),
            EngineKind::Identity
        );
        // An oddball rate with L beyond the threshold routes to the general path.
        assert_eq!(
            PolyphaseResampler::new(44101, 16000).unwrap().engine_kind(),
            EngineKind::General
        );

        // Every common rate, to 16000 and to 48000, routes to the exact engine.
        let rates = [
            8000u32, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000,
        ];
        for &target in &[16000u32, 48000u32] {
            for &src in &rates {
                let kind = PolyphaseResampler::new(src, target).unwrap().engine_kind();
                let expected = if src == target {
                    EngineKind::Identity
                } else {
                    EngineKind::Exact
                };
                assert_eq!(kind, expected, "{src}->{target} routed to {kind:?}");
            }
        }
    }

    #[test]
    fn general_chunk_seam_bit_invariance() {
        // 44101 -> 16000 (downsampling) and 16000 -> 44101 (upsampling, more
        // than one output per input) both route to the general engine.
        let strategies: &[&[usize]] =
            &[&[1], &[2], &[3], &[7], &[13], &[64], &[0, 1, 5, 13, 0, 97]];
        for &(in_rate, out_rate) in &[(44101u32, 16000u32), (16000u32, 44101u32)] {
            let r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
            assert_eq!(r.engine_kind(), EngineKind::General);

            let input = signal(6000);
            let single = collect_single(in_rate, out_rate, &input);
            for sizes in strategies {
                let chunked = collect_chunked(in_rate, out_rate, &input, sizes);
                assert_bit_identical(
                    &single,
                    &chunked,
                    &format!("general {in_rate}->{out_rate} {sizes:?}"),
                );
            }
            println!(
                "general chunk-seam {in_rate}->{out_rate}: {} outputs, bit-identical across {} chunkings",
                single.len(),
                strategies.len()
            );
        }
    }

    #[test]
    fn engine_selection_boundary_at_max_exact_phases() {
        // 1023 -> 1024 is coprime, so L = 1024 = MAX_EXACT_PHASES: the largest
        // reduced phase count the exact engine accepts.
        let r = PolyphaseResampler::new(1023, 1024).unwrap();
        assert_eq!(r.engine_kind(), EngineKind::Exact);
        assert_eq!(r.as_exact().core.l, MAX_EXACT_PHASES);

        // 1024 -> 1025 is coprime, so L = 1025, one past the cap: general.
        let r = PolyphaseResampler::new(1024, 1025).unwrap();
        assert_eq!(r.engine_kind(), EngineKind::General);
    }

    #[test]
    fn debug_reports_rates_engine_latency_and_stream_state() {
        let mut r = PolyphaseResampler::new(48000, 16000).unwrap();
        let s = format!("{r:?}");
        assert!(s.contains("PolyphaseResampler"), "debug output: {s}");
        assert!(s.contains("48000"), "debug output: {s}");
        assert!(s.contains("16000"), "debug output: {s}");
        assert!(s.contains("\"exact\""), "debug output: {s}");
        assert!(s.contains("latency_samples: 106"), "debug output: {s}");

        // The stream state governs whether process is accepted, so Debug
        // reports it through the whole lifecycle.
        assert!(s.contains("stream: \"fresh\""), "debug output: {s}");
        let mut out = Vec::new();
        r.process(&signal(10), &mut out).unwrap();
        let s = format!("{r:?}");
        assert!(s.contains("stream: \"active\""), "debug output: {s}");
        r.flush(&mut out);
        let s = format!("{r:?}");
        assert!(s.contains("stream: \"flushed\""), "debug output: {s}");
        r.reset();
        let s = format!("{r:?}");
        assert!(s.contains("stream: \"fresh\""), "debug output: {s}");

        let id = PolyphaseResampler::new(16000, 16000).unwrap();
        let s = format!("{id:?}");
        assert!(s.contains("\"identity\""), "debug output: {s}");

        let g = PolyphaseResampler::new(44101, 16000).unwrap();
        let s = format!("{g:?}");
        assert!(s.contains("\"general\""), "debug output: {s}");
    }

    #[test]
    fn general_latency_saturates_instead_of_wrapping() {
        // 1 -> 4_000_000_000 constructs (the tap cap bounds N, not the ratio;
        // N here is about 108k taps) but its true group delay is about 4.2e11
        // output samples, past a 32-bit usize. The reported latency must be
        // the saturating conversion of the exact u64 value on every target:
        // on 64-bit that is the exact value, on 32-bit it is usize::MAX, and a
        // wrapping conversion would match neither.
        let (in_rate, out_rate) = (1u32, 4_000_000_000u32);
        let r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
        assert_eq!(r.engine_kind(), EngineKind::General);

        let n = kernel::general_prototype_len(
            in_rate,
            out_rate,
            GENERAL_PHASES,
            kernel::DESIGN_STOPBAND_DB,
        );
        let num = (n - 1) * u64::from(out_rate);
        let den = 2 * GENERAL_PHASES as u64 * u64::from(in_rate);
        let true_latency = (num + den / 2) / den;
        assert!(
            true_latency > u64::from(u32::MAX),
            "pair must exercise the past-32-bit latency range (got {true_latency})"
        );
        let expected = usize::try_from(true_latency).unwrap_or(usize::MAX);
        assert_eq!(r.latency_samples(), expected);
    }

    #[test]
    fn general_latency_matches_impulse_peak() {
        let r = PolyphaseResampler::new(44101, 16000).unwrap();
        let reported = r.latency_samples();
        let out = collect_single(44101, 16000, &[1.0]);
        let peak = argmax_abs(&out);
        println!("general 44101->16000: impulse peak {peak}, reported latency {reported}");
        assert_eq!(peak, reported);
    }

    #[test]
    fn exact_vs_general_consistency() {
        // 44100 -> 16000 is exact (L=160) by default; force it through the
        // general engine and compare. The two use different prototype lengths,
        // so their true group delays differ by a small sub-sample fraction
        // (both round to latency 106). A sample-by-sample comparison would be
        // dominated by that timing offset, not by quality, so consistency is
        // measured in amplitude (phase-invariant): both engines must pass each
        // passband tone at the same gain, to a tight floor.
        let in_rate = 44100u32;
        let out_rate = 16000u32;
        let r_out = f64::from(out_rate);
        let mut worst_db = f64::NEG_INFINITY;
        for &f in &[500.0, 1500.0, 3000.0, 5000.0, 7000.0] {
            let input = sine(f, f64::from(in_rate), 8000);

            let mut exact = PolyphaseResampler::new(in_rate, out_rate).unwrap();
            assert_eq!(exact.engine_kind(), EngineKind::Exact);
            let mut a = Vec::new();
            exact.process(&input, &mut a).unwrap();
            exact.flush(&mut a);

            let mut general = PolyphaseResampler::new_forced_general(in_rate, out_rate);
            let mut b = Vec::new();
            general.process(&input, &mut b).unwrap();
            general.flush(&mut b);

            let amp_e = tone_amplitude(&a[400..a.len() - 400], f, r_out);
            let amp_g = tone_amplitude(&b[400..b.len() - 400], f, r_out);
            let diff_db = 20.0 * (amp_e - amp_g).abs().log10();
            if diff_db > worst_db {
                worst_db = diff_db;
            }
        }
        println!(
            "exact-vs-general passband amplitude consistency 44100->16000: worst {worst_db:.2} dB"
        );
        assert!(
            worst_db <= -60.0,
            "exact and general passband amplitudes differ by {worst_db:.2} dB, above the -60 dB floor"
        );
    }

    // FNV-1a over the f64 bit patterns, little-endian, in index order.
    fn fnv1a_f64(values: &[f64]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for v in values {
            for b in v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    fn count_negative_zeros(values: &[f64]) -> usize {
        values
            .iter()
            .filter(|v| v.to_bits() == (-0.0_f64).to_bits())
            .count()
    }

    #[test]
    fn shipped_tables_are_byte_pinned() {
        // The kernel tests pin the f64 prototype one stage upstream; this pins
        // the table the engines actually read (phase-decomposed, L-scaled,
        // f32-quantized, widened to f64), so a defect introduced during
        // decomposition (ordering, scaling, padding, or the sign of an exactly
        // zero tap) fails here even when it provably cannot move any output
        // sample. The negative-zero slot count is asserted separately because
        // the sign of a zero tap is the class a high-volume output A/B cannot
        // see. The pinned hashes were generated from tables verified
        // byte-identical to the widened published-0.3.0 tables by this
        // release's cross-build coefficient compare.
        let exact: &[(u32, u32, usize, usize, u64)] = &[
            (48_000, 16_000, 637, 3, 0x1108_b704_47b4_7158),
            (44_100, 16_000, 93_600, 2, 0x8058_2cce_9b84_4207),
        ];
        for &(in_rate, out_rate, slots, neg_zeros, pin) in exact {
            let r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
            let table = &r.as_exact().core.table;
            assert_eq!(table.len(), slots, "{in_rate}->{out_rate} table length");
            assert_eq!(
                count_negative_zeros(table),
                neg_zeros,
                "{in_rate}->{out_rate} negative-zero slot count"
            );
            let h = fnv1a_f64(table);
            assert_eq!(
                h, pin,
                "{in_rate}->{out_rate} table hash {h:#018x} differs from the pin"
            );
        }

        let r = PolyphaseResampler::new(44_101, 16_000).unwrap();
        let table = &r.as_general().core.table;
        assert_eq!(table.len(), 299_520, "44101->16000 table length");
        assert_eq!(
            count_negative_zeros(table),
            0,
            "44101->16000 negative-zero slot count"
        );
        let h = fnv1a_f64(table);
        assert_eq!(
            h, 0x59f3_850c_028a_77e1,
            "44101->16000 table hash {h:#018x} differs from the pin"
        );
    }

    #[test]
    fn general_latency_pinned_for_16000_to_44101() {
        // 16000 -> 44101 previously had no latency coverage anywhere. Its
        // rounding remainder is nonzero but below one half (the saturation
        // test's pair has a remainder of exactly zero), so this pin catches a
        // ceil-direction regression of the latency rounding term, while
        // general_latency_matches_impulse_peak (remainder above one half)
        // catches truncation: the two general pairs bracket the term. The pin
        // is the closed-form group delay
        // round((N-1) * out / (2 * phases * in)); the impulse-peak assertion
        // ties it to the realized filter.
        let r = PolyphaseResampler::new(16_000, 44_101).unwrap();
        assert_eq!(r.engine_kind(), EngineKind::General);
        assert_eq!(r.latency_samples(), 292);
        let out = collect_single(16_000, 44_101, &[1.0]);
        assert_eq!(argmax_abs(&out), r.latency_samples());
    }

    #[test]
    fn general_no_steady_state_reallocation() {
        let mut r = PolyphaseResampler::new(44101, 16000).unwrap();
        let ring_cap = r.as_general().hist.capacity();
        let table_cap = r.as_general().core.table.capacity();
        let input = signal(64);
        let mut out = Vec::with_capacity(1 << 20);
        for _ in 0..1000 {
            r.process(&input, &mut out).unwrap();
        }
        r.flush(&mut out);
        assert_eq!(
            r.as_general().hist.capacity(),
            ring_cap,
            "hist must not reallocate"
        );
        assert_eq!(
            r.as_general().core.table.capacity(),
            table_cap,
            "table must not reallocate"
        );
    }
}
