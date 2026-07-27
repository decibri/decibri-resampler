//! Compares two raw LE f32 files sample-for-sample.
//!
//! Usage: cmp <file_a> <file_b>
//!
//! Reports the total sample count, the number of differing samples, differing
//! samples per million, the maximum absolute difference, the maximum ULP
//! distance (order-preserving integer mapping of the f32 bit patterns), any
//! NaN disagreements, and the first few differing indices with both values.
//!
//! Exit code contract: 0 only when the files are bit-identical; 1 when any
//! sample differs; 2 on a usage error or a length mismatch (itself a finding).
//! A missing or unreadable input aborts by panic (exit 101, also nonzero).
//! A script or CI wiring can therefore gate on the exit code alone.

use std::fs;

/// Monotone order-preserving map of an f32 bit pattern to an integer, so ULP
/// distance is a plain integer difference. -0.0 and +0.0 map to 0.
fn ord_key(bits: u32) -> i64 {
    if bits & 0x8000_0000 != 0 {
        -((bits & 0x7FFF_FFFF) as i64)
    } else {
        (bits & 0x7FFF_FFFF) as i64
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: cmp <file_a> <file_b>");
        std::process::exit(2);
    }
    let a = fs::read(&args[1]).unwrap();
    let b = fs::read(&args[2]).unwrap();
    if a.len() != b.len() {
        println!(
            "CMP LENGTH_MISMATCH a_bytes={} b_bytes={} a_samples={} b_samples={}",
            a.len(),
            b.len(),
            a.len() / 4,
            b.len() / 4
        );
        std::process::exit(2);
    }
    let n = a.len() / 4;

    let mut diffs: u64 = 0;
    let mut nan_disagree: u64 = 0;
    let mut max_abs: f64 = 0.0;
    let mut max_ulp: i64 = 0;
    let mut first: Vec<String> = Vec::new();

    for i in 0..n {
        let ba = u32::from_le_bytes(a[i * 4..i * 4 + 4].try_into().unwrap());
        let bb = u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
        if ba == bb {
            continue;
        }
        let fa = f32::from_bits(ba);
        let fb = f32::from_bits(bb);
        // Bitwise-different but numerically equal (-0.0 vs 0.0) still counts:
        // the crate's determinism contract is bit-exactness.
        diffs += 1;
        if fa.is_nan() != fb.is_nan() {
            nan_disagree += 1;
        }
        if !fa.is_nan() && !fb.is_nan() {
            let ad = (f64::from(fa) - f64::from(fb)).abs();
            if ad > max_abs {
                max_abs = ad;
            }
            let ulp = (ord_key(ba) - ord_key(bb)).abs();
            if ulp > max_ulp {
                max_ulp = ulp;
            }
        }
        if first.len() < 5 {
            first.push(format!("[{i}] {fa:?}({ba:#010x}) vs {fb:?}({bb:#010x})"));
        }
    }

    let per_million = diffs as f64 * 1e6 / n as f64;
    println!(
        "CMP n={n} diffs={diffs} diffs_per_million={per_million:.4} max_abs_diff={max_abs:.3e} \
         max_ulp={max_ulp} nan_disagree={nan_disagree} first={first:?}"
    );
    if diffs > 0 {
        std::process::exit(1);
    }
}
