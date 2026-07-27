//! A/B dump harness: deterministic multi-stream run writing raw LE f32 output.
//!
//! Usage: dump <in_rate> <out_rate> <target_outputs> <out_path>
//!
//! Everything (signal, chunk sizes, stream lengths, lifecycle choices) derives
//! from one fixed xorshift32 stream consumed in a fixed order, so two builds of
//! this identical file over the same library API produce output files that are
//! comparable sample-for-sample. Every stream ends with a flush followed by an
//! explicit reset, the one documented restart path: process after flush is
//! rejected from 0.4.0, so the restart is always explicit. Chunk seams, flush
//! tails, and the reset restart are exercised at volume. Under 0.3.1 and
//! earlier the explicit reset produces the same output as the removed
//! auto-restart path, so dumps from this source are comparable across that
//! boundary.

use decibri_resampler::{PolyphaseResampler, Resampler};
use std::fs::File;
use std::io::{BufWriter, Write};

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

fn drain(w: &mut BufWriter<File>, out: &mut Vec<f32>, total: &mut u64) {
    for &s in out.iter() {
        w.write_all(&s.to_le_bytes()).unwrap();
    }
    *total += out.len() as u64;
    out.clear();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 {
        eprintln!("usage: dump <in_rate> <out_rate> <target_outputs> <out_path>");
        std::process::exit(2);
    }
    let in_rate: u32 = args[1].parse().unwrap();
    let out_rate: u32 = args[2].parse().unwrap();
    let target_outputs: u64 = args[3].parse().unwrap();
    let path = &args[4];

    let mut rng = Rng(0x2468_ACE1);
    let mut r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
    let file = File::create(path).unwrap();
    let mut w = BufWriter::with_capacity(1 << 20, file);

    let mut total: u64 = 0;
    let mut streams: u64 = 0;
    let mut out: Vec<f32> = Vec::with_capacity(1 << 16);

    while total < target_outputs {
        // Stream length in input samples: 20_000 .. 219_999.
        let stream_len = 20_000 + (rng.next() % 200_000) as usize;
        let mut fed = 0usize;
        while fed < stream_len {
            let roll = rng.next();
            if roll.is_multiple_of(31) {
                // Occasional empty call: must be a no-op mid-stream.
                r.process(&[], &mut out).unwrap();
                continue;
            }
            // Chunk sizes 1..=4096 with a bias toward 1 (seam stress).
            let mut chunk = if roll.is_multiple_of(17) {
                1
            } else {
                1 + (roll % 4096) as usize
            };
            chunk = chunk.min(stream_len - fed);
            let buf: Vec<f32> = (0..chunk).map(|_| rng.sample()).collect();
            r.process(&buf, &mut out).unwrap();
            fed += chunk;
            drain(&mut w, &mut out, &mut total);
        }
        r.flush(&mut out);
        drain(&mut w, &mut out, &mut total);
        r.reset();
        streams += 1;
    }
    w.flush().unwrap();
    println!("DUMP {in_rate} {out_rate} outputs={total} streams={streams}");
}
