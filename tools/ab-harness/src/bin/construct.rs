//! Construction timing: repeated `PolyphaseResampler::new` for one rate pair.
//!
//! Usage: construct <in_rate> <out_rate> [reps=50]
//!
//! Three warmup constructions run first and are discarded. Each timed
//! repetition constructs one resampler and drops it; the reported figures are
//! the median and minimum wall time over the repetitions. Construction cost
//! scales with the prototype length of the pair, not with the audio
//! processed.

use decibri_resampler::PolyphaseResampler;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: construct <in_rate> <out_rate> [reps=50]");
        std::process::exit(2);
    }
    let in_rate: u32 = args[1].parse().unwrap();
    let out_rate: u32 = args[2].parse().unwrap();
    let reps: usize = args.get(3).map_or(50, |s| s.parse().unwrap());

    let mut times: Vec<f64> = Vec::with_capacity(reps);
    for iter in 0..(3 + reps) {
        let t0 = Instant::now();
        let r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        black_box(&r);
        drop(r);
        if iter >= 3 {
            times.push(dt);
        }
    }

    let mut sorted = times.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = sorted[sorted.len() / 2];
    let min = sorted[0];
    println!("CONSTRUCT {in_rate} {out_rate} reps={reps} median_ms={median:.4} min_ms={min:.4}");
}
