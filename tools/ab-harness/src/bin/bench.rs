//! Timing harness: processes a fixed deterministic signal in 480-sample chunks
//! (10 ms at 48 kHz), a streaming-shaped load, then flushes. Reports
//! per-iteration wall time for 60 seconds of audio.
//!
//! Usage: bench <in_rate> <out_rate> [seconds=60] [iters=10]
//!
//! Two warmup iterations run first and are discarded. Each iteration is a full
//! fresh stream: flush ends it and an explicit reset starts the next. The
//! output Vec is pre-sized and cleared between iterations so allocation is out
//! of the measurement.

use decibri_resampler::{PolyphaseResampler, Resampler};
use std::hint::black_box;
use std::time::Instant;

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn sample(&mut self) -> f32 {
        ((self.next() >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: bench <in_rate> <out_rate> [seconds=60] [iters=10]");
        std::process::exit(2);
    }
    let in_rate: u32 = args[1].parse().unwrap();
    let out_rate: u32 = args[2].parse().unwrap();
    let seconds: u64 = args.get(3).map_or(60, |s| s.parse().unwrap());
    let iters: usize = args.get(4).map_or(10, |s| s.parse().unwrap());

    let n = (seconds * u64::from(in_rate)) as usize;
    let mut rng = Rng(0x1357_9BDF);
    let input: Vec<f32> = (0..n).map(|_| rng.sample()).collect();

    let mut r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
    let cap = (seconds * u64::from(out_rate)) as usize + 65_536;
    let mut out: Vec<f32> = Vec::with_capacity(cap);

    let mut times: Vec<f64> = Vec::with_capacity(iters);
    let mut outputs = 0usize;
    for iter in 0..(2 + iters) {
        out.clear();
        let t0 = Instant::now();
        for chunk in input.chunks(480) {
            r.process(chunk, &mut out).unwrap();
        }
        r.flush(&mut out);
        r.reset();
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        black_box(&out);
        outputs = out.len();
        if iter >= 2 {
            times.push(dt);
        }
    }

    let mut sorted = times.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = sorted[sorted.len() / 2];
    let min = sorted[0];
    let times_fmt: Vec<String> = times.iter().map(|t| format!("{t:.2}")).collect();
    println!(
        "BENCH {in_rate} {out_rate} seconds={seconds} median_ms={median:.2} min_ms={min:.2} \
         outputs={outputs} times_ms=[{}]",
        times_fmt.join(", ")
    );
}
