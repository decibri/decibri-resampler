use std::fmt;

/// Errors produced by the resampler.
///
/// This enum is `#[non_exhaustive]`: consumers pattern-matching on it must
/// include a `_ =>` catch-all arm so future variant additions are not
/// source-breaking.
#[derive(Debug)]
#[non_exhaustive]
pub enum ResamplerError {
    /// A construction sample rate was zero. Input and output rates must both
    /// be greater than zero.
    ZeroSampleRate,

    /// Construction rejected a rate pair whose anti-aliasing filter would
    /// exceed the crate's maximum supported prototype length.
    ///
    /// The payload carries the offending rates; they are not formatted into the
    /// Display string, so the message text stays stable.
    RatePairUnsupported { in_rate: u32, out_rate: u32 },

    /// A [`process`](crate::Resampler::process) call arrived after a
    /// [`flush`](crate::Resampler::flush) with no intervening
    /// [`reset`](crate::Resampler::reset).
    ///
    /// The call is rejected whole: no input is consumed, nothing is appended
    /// to the output buffer, and no internal state changes. The instance
    /// remains usable; calling `reset` starts the next stream.
    ProcessAfterFlush,
}

impl fmt::Display for ResamplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // `write_str` writes the text as it is. Do not format it through
        // `Formatter::pad` or a `&str`. Either one applies the caller's width
        // and precision, and the message would then change with the format
        // specification.
        f.write_str(match self {
            Self::ZeroSampleRate => "sample rate must be greater than 0",
            Self::RatePairUnsupported { .. } => {
                "the requested rate pair requires a filter larger than the supported maximum"
            }
            Self::ProcessAfterFlush => "process after flush requires a reset",
        })
    }
}

// No variant wraps another error, so the default `source` of `None` is correct.
impl std::error::Error for ResamplerError {}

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

    // One value of every variant.
    fn every_variant() -> [ResamplerError; 3] {
        [
            ResamplerError::ZeroSampleRate,
            ResamplerError::RatePairUnsupported {
                in_rate: 4_000_000_001,
                out_rate: 16_000,
            },
            ResamplerError::ProcessAfterFlush,
        ]
    }

    #[test]
    fn display_strings_are_fixed() {
        // The Display text is part of the observable surface consumers may
        // log; it is fixed per variant and carries no formatted values.
        let expected = [
            "sample rate must be greater than 0",
            "the requested rate pair requires a filter larger than the supported maximum",
            "process after flush requires a reset",
        ];
        for (error, text) in every_variant().iter().zip(expected) {
            assert_eq!(error.to_string(), text);
        }
        // The rates of `RatePairUnsupported` do not reach the text.
        assert_eq!(
            ResamplerError::RatePairUnsupported {
                in_rate: 1,
                out_rate: 2,
            }
            .to_string(),
            expected[1]
        );
    }

    #[test]
    fn display_ignores_the_format_specification() {
        // A width, a fill, an alignment or a precision leaves the message
        // whole and unpadded.
        for error in every_variant() {
            let plain = error.to_string();
            assert_eq!(format!("{error:>90}"), plain);
            assert_eq!(format!("{error:<90}"), plain);
            assert_eq!(format!("{error:*^90}"), plain);
            assert_eq!(format!("{error:.5}"), plain);
            assert_eq!(format!("{error:90.5}"), plain);
        }
    }

    #[test]
    fn no_variant_has_a_source() {
        use std::error::Error;
        for error in every_variant() {
            assert!(error.source().is_none(), "{error:?} has a source");
        }
    }
}
