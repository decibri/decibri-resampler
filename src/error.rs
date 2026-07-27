use thiserror::Error;

/// Errors produced by the resampler.
///
/// This enum is `#[non_exhaustive]`: consumers pattern-matching on it must
/// include a `_ =>` catch-all arm so future variant additions are not
/// source-breaking.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ResamplerError {
    /// A construction sample rate was zero. Input and output rates must both
    /// be greater than zero.
    #[error("sample rate must be greater than 0")]
    ZeroSampleRate,

    /// Construction rejected a rate pair whose anti-aliasing filter would
    /// exceed the crate's maximum supported prototype length.
    ///
    /// The payload carries the offending rates; they are not formatted into the
    /// Display string, so the message text stays stable.
    #[error("the requested rate pair requires a filter larger than the supported maximum")]
    RatePairUnsupported { in_rate: u32, out_rate: u32 },

    /// A [`process`](crate::Resampler::process) call arrived after a
    /// [`flush`](crate::Resampler::flush) with no intervening
    /// [`reset`](crate::Resampler::reset).
    ///
    /// The call is rejected whole: no input is consumed, nothing is appended
    /// to the output buffer, and no internal state changes. The instance
    /// remains usable; calling `reset` starts the next stream.
    #[error("process after flush requires a reset")]
    ProcessAfterFlush,
}

impl ResamplerError {
    /// The `(in_rate, out_rate)` pair the error carries, when the variant has
    /// one.
    ///
    /// Lets a caller matching with a `_ =>` catch-all (as `#[non_exhaustive]`
    /// requires) report the offending rates without destructuring each
    /// rate-carrying variant, including ones added later.
    pub fn rates(&self) -> Option<(u32, u32)> {
        match self {
            Self::RatePairUnsupported { in_rate, out_rate } => Some((*in_rate, *out_rate)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_accessor_reports_the_carried_pair() {
        assert_eq!(ResamplerError::ZeroSampleRate.rates(), None);
        assert_eq!(ResamplerError::ProcessAfterFlush.rates(), None);
        assert_eq!(
            ResamplerError::RatePairUnsupported {
                in_rate: 4_000_000_001,
                out_rate: 16_000,
            }
            .rates(),
            Some((4_000_000_001, 16_000))
        );
    }

    #[test]
    fn display_strings_are_fixed() {
        // The Display text is part of the observable surface consumers may
        // log; it is fixed per variant and carries no formatted values.
        assert_eq!(
            ResamplerError::ProcessAfterFlush.to_string(),
            "process after flush requires a reset"
        );
    }
}
