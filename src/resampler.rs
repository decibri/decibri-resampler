//! The streaming [`Resampler`] trait, this crate's public seam.

use crate::ResamplerError;

/// A streaming, stateful sample-rate resampler for mono `f32` audio.
///
/// An implementation converts a continuous stream of mono `f32` samples from a
/// fixed input rate to a fixed output rate. It is a long-lived object fed one
/// chunk after another for the life of a stream, not a one-shot whole-buffer
/// function: it carries internal state (anti-alias filter history and the
/// fractional sample position) between calls.
///
/// An implementation is constructed for a single `(input_rate, output_rate)`
/// pair plus any quality parameter. The rate pair is fixed for the lifetime of
/// the instance; a different rate pair requires a new instance. Construction
/// validates the rates and returns [`ResamplerError`] when a rate is invalid.
/// Once an instance exists, the one fallible operation is
/// [`process`](Resampler::process), which is rejected when it is called after
/// a [`flush`](Resampler::flush) with no intervening
/// [`reset`](Resampler::reset); every other method is infallible.
///
/// # The streaming carry
///
/// Successive [`process`](Resampler::process) calls carry filter history and the
/// fractional sample position across the chunk boundary, so the boundary is
/// invisible in the output. Feeding a stream as many small chunks and then
/// calling [`flush`](Resampler::flush) once produces the same output samples, in
/// the same order, as feeding the whole stream in a single call followed by a
/// single `flush`.
///
/// # Output length
///
/// Because resampling changes the sample count, the number of samples produced
/// per call varies. [`process`](Resampler::process) appends its output to the
/// caller-owned buffer and may append nothing when the input is too small to
/// produce a complete output sample, in which case the input is retained
/// internally and contributes to a later call. The number of samples a call
/// produces is the growth in the output buffer's length.
///
/// [`process`](Resampler::process) and [`flush`](Resampler::flush) append to
/// the caller's buffer and never clear it. Growing the buffer reallocates it
/// when its spare capacity is too small. Each call has a bound on what it
/// appends, where `in` and `out` are the input and output rates.
///
/// - One `process` call of `n` input samples appends at most
///   `ceil(n * out / in)` samples.
/// - One `flush` appends at most `2 * latency_samples() + 1` samples.
///
/// A caller that reserves that much spare capacity before a call gets no
/// allocation from the call.
/// [`PolyphaseResampler`](crate::PolyphaseResampler) reports both bounds for
/// an instance, with
/// [`max_output_len`](crate::PolyphaseResampler::max_output_len) and
/// [`max_flush_len`](crate::PolyphaseResampler::max_flush_len). With the
/// `tracing` feature on, `flush` and `reset` emit a diagnostic event, and what
/// a subscriber allocates to handle it is outside this contract.
///
/// # End of stream: flush, then reset
///
/// At end of stream, call [`flush`](Resampler::flush) to drain the samples
/// still held in the filter's group-delay tail and any partial-frame carry, so
/// the final audio is not dropped; those samples are appended to the caller's
/// buffer. `flush` is idempotent: a repeated `flush` with no intervening input
/// appends nothing, and a `flush` on an instance that has processed no samples
/// since construction or the last [`reset`](Resampler::reset) also appends
/// nothing.
///
/// A `flush` states that the stream is over. A subsequent
/// [`process`](Resampler::process) call contradicts that statement, so it is
/// rejected with [`ResamplerError::ProcessAfterFlush`]: the call consumes no
/// input, appends nothing, and changes no state, and the instance stays
/// flushed. This holds for an empty `input` too, since invoking `process` is
/// itself the assertion that the stream continues. The instance is not
/// poisoned: `reset` clears the condition and starts the next stream on the
/// same instance.
///
/// The asymmetry with repeated `flush` is deliberate. Flushing again restates
/// that the stream has ended, which is redundant but not contradictory, so it
/// stays silent; processing after a flush states two contradictory things
/// about the stream, and the contradiction is reported rather than resolved
/// silently. This lifecycle applies uniformly to every implementation path,
/// including the identity bypass.
///
/// # Identity bypass
///
/// When the input and output rates are equal,
/// [`is_identity`](Resampler::is_identity) returns `true` and the implementation
/// is a passthrough: [`process`](Resampler::process) appends the input unchanged
/// with no filtering, [`latency_samples`](Resampler::latency_samples) is `0`, and
/// [`flush`](Resampler::flush) appends nothing. The output is byte-identical to
/// the input.
///
/// # Input assumptions
///
/// The stream is a single mono channel of `f32`, nominally in `[-1.0, 1.0]`.
/// Multi-channel downmix and sample-format conversion are the caller's
/// responsibility and happen before [`process`](Resampler::process); this trait
/// does not deinterleave, downmix, or convert sample formats.
///
/// Implementations are [`Send`], so an instance can be handed between threads.
pub trait Resampler: Send {
    /// Resamples `input` and appends the produced samples to `output`.
    ///
    /// `input` is mono `f32` of any length, including empty. The number of
    /// samples produced varies and may be zero for a small input; it is the
    /// growth in `output.len()` across the call. State carries across calls so
    /// the chunk boundary is invisible (see the [trait](Resampler) contract).
    /// `output` is appended to, never cleared, and the caller owns it.
    ///
    /// Non-finite input samples (`NaN`, infinities) propagate through the filter
    /// to the output and are not detected or altered. One non-finite sample
    /// affects the output for the duration of the filter history: every output
    /// whose tap window overlaps it, spanning the filter's full tap length
    /// (about twice the reported [`latency_samples`](Resampler::latency_samples)).
    /// Sanitizing input is the caller's responsibility.
    ///
    /// # Errors
    ///
    /// Returns [`ResamplerError::ProcessAfterFlush`] when called after
    /// [`flush`](Resampler::flush) with no intervening
    /// [`reset`](Resampler::reset), including when `input` is empty. The
    /// rejected call consumes no input, appends nothing to `output`, and
    /// changes no state; `reset` clears the condition (see the
    /// [trait](Resampler) contract).
    fn process(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<(), ResamplerError>;

    /// Drains the end-of-stream tail into `output`.
    ///
    /// Appends the samples still held in the filter's group-delay tail and any
    /// partial-frame carry, so the final audio is not dropped. Call it at end
    /// of stream. It is idempotent and appends nothing when no samples were
    /// processed. After a flush, a [`process`](Resampler::process) call is
    /// rejected until [`reset`](Resampler::reset) is called (see the
    /// [trait](Resampler) contract). For an identity bypass it appends
    /// nothing.
    fn flush(&mut self, output: &mut Vec<f32>);

    /// Returns the constant algorithmic latency, in output samples.
    ///
    /// This is the anti-alias filter's group delay expressed at the output rate.
    /// It is constant for the instance and is `0` for an identity bypass.
    /// Callers use it to account for the delay the resampler introduces. For a
    /// pathological rate pair whose group delay exceeds the target's `usize`
    /// range (reachable only far outside real audio rates), the reported value
    /// saturates at `usize::MAX` rather than wrapping.
    fn latency_samples(&self) -> usize;

    /// Returns `true` when the input and output rates are equal.
    ///
    /// In that case the resampler is a passthrough: the output equals the input
    /// and [`latency_samples`](Resampler::latency_samples) is `0`.
    fn is_identity(&self) -> bool;

    /// Clears all streaming state, returning the instance to its
    /// just-constructed condition.
    ///
    /// Filter history, the fractional sample position, and any retained input are
    /// cleared; the configured rates and filter geometry are kept and no
    /// reallocation occurs. Use it to restart a stream on the same instance.
    fn reset(&mut self);
}
