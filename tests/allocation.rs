//! Proves that `process`, `flush` and `reset` make no allocation, no
//! reallocation and no free. The condition is an output buffer with the spare
//! capacity that `max_output_len` and `max_flush_len` report.
//!
//! The file installs a global allocator that wraps the system allocator and
//! counts each call. It counts only on a thread that asks for it. The test
//! harness runs tests on parallel threads, so a count shared by every thread
//! would include the allocations of other tests.

#![deny(clippy::undocumented_unsafe_blocks)]
#![deny(unsafe_op_in_unsafe_fn)]

use decibri_resampler::{PolyphaseResampler, Resampler, ResamplerError};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::thread::LocalKey;

thread_local! {
    // Each key has a `const` initializer and holds a `Cell` of a plain value.
    // On a target with native thread-local storage, such a key needs no lazy
    // setup and no destructor. The allocator can then read and write it
    // without an allocation of its own.
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static REALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static FREES: Cell<usize> = const { Cell::new(0) };
}

/// Adds one to `counter` when the current thread is counting.
///
/// `try_with` returns an error where `with` panics. The allocator must not
/// panic, so a call that cannot reach a key counts nothing.
fn record(counter: &'static LocalKey<Cell<usize>>) {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        let _ = counter.try_with(|count| count.set(count.get() + 1));
    }
}

struct CountingAllocator;

// SAFETY: every method passes its arguments to `System` unchanged and returns
// what `System` returns, so `System` upholds the `GlobalAlloc` contract for
// this type. `record` touches the thread-local `Cell`s above only. On a
// target with native thread-local storage that access never allocates, so no
// method enters the allocator again.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(&ALLOCATIONS);
        // SAFETY: the caller meets the contract of `GlobalAlloc::alloc`, and
        // `layout` reaches `System` unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(&ALLOCATIONS);
        // SAFETY: the caller meets the contract of
        // `GlobalAlloc::alloc_zeroed`, and `layout` reaches `System`
        // unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record(&FREES);
        // SAFETY: the caller guarantees that this allocator returned `ptr`
        // for `layout`. Every block of this allocator comes from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(&REALLOCATIONS);
        // SAFETY: the caller guarantees that this allocator returned `ptr`
        // for `layout`, and that `new_size` meets the contract of
        // `GlobalAlloc::realloc`. Every block of this allocator comes from
        // `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// What the allocator counted on one thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Counts {
    allocations: usize,
    reallocations: usize,
    frees: usize,
}

const NONE: Counts = Counts {
    allocations: 0,
    reallocations: 0,
    frees: 0,
};

/// Runs `work` and returns its result with the calls that the allocator
/// counted on this thread while it ran.
///
/// The result leaves the counted region before it is dropped, so a caller
/// that inspects it adds nothing to the counts.
fn count<T>(work: impl FnOnce() -> T) -> (T, Counts) {
    ALLOCATIONS.set(0);
    REALLOCATIONS.set(0);
    FREES.set(0);
    COUNTING.set(true);
    let result = work();
    COUNTING.set(false);
    let counts = Counts {
        allocations: ALLOCATIONS.get(),
        reallocations: REALLOCATIONS.get(),
        frees: FREES.get(),
    };
    (result, counts)
}

/// Deterministic broadband input in [-1, 1).
fn signal(len: usize) -> Vec<f32> {
    let mut state = 0x1234_5678_u32;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Leaves `buffer` with `spare` unused slots and no more than the allocator
/// adds on its own.
fn set_spare_capacity(buffer: &mut Vec<f32>, spare: usize) {
    buffer.shrink_to_fit();
    buffer.reserve_exact(spare);
    assert!(buffer.capacity() - buffer.len() >= spare);
}

// ---- Controls --------------------------------------------------------------

#[test]
fn the_counter_sees_an_allocation_a_reallocation_and_a_free() {
    // A full buffer, so the push below must grow it.
    let mut buffer = vec![0_u8; 16];
    while buffer.len() < buffer.capacity() {
        buffer.push(0);
    }

    let ((), counts) = count(|| {
        // `black_box` keeps the optimizer from removing the allocation.
        let boxed = std::hint::black_box(Box::new(7_u64));
        drop(boxed);
        buffer.push(1);
    });

    assert!(
        counts.allocations >= 1,
        "a `Box` must count as an allocation: {counts:?}"
    );
    assert!(
        counts.frees >= 1,
        "a dropped `Box` must count as a free: {counts:?}"
    );
    assert!(
        counts.reallocations >= 1,
        "a push past the capacity must count as a reallocation: {counts:?}"
    );
}

#[test]
fn counting_adds_no_call_of_its_own() {
    let ((), counts) = count(|| {});
    assert_eq!(counts, NONE);

    // A push into spare capacity is the case the resampler tests rely on.
    let mut buffer: Vec<f32> = Vec::with_capacity(8);
    let ((), counts) = count(|| buffer.push(1.0));
    assert_eq!(counts, NONE);
    assert_eq!(buffer.len(), 1);
}

// ---- The resampler ---------------------------------------------------------

/// Drives one instance through a whole stream and the start of the next, and
/// requires that no counted call happens inside `process`, `flush` or
/// `reset`.
fn assert_no_allocation(in_rate: u32, out_rate: u32, engine: &str) {
    let context = format!("{in_rate}->{out_rate}");
    let mut r = PolyphaseResampler::new(in_rate, out_rate).unwrap();
    assert!(
        format!("{r:?}").contains(&format!("engine: \"{engine}\"")),
        "{context} must use the {engine} engine: {r:?}"
    );

    // A stream length that is a multiple of `period` ends in the state of a
    // stream start, where `flush` appends its maximum.
    let period = (in_rate / gcd(in_rate, out_rate)) as usize;
    let input = signal(period.max(480));
    let chunk = &input[..480];
    let mut fed = 0usize;

    // The first `process` after construction. It reaches its bound, so the
    // buffer has no slot to spare.
    let bound = r.max_output_len(chunk.len());
    let mut output: Vec<f32> = Vec::with_capacity(bound);
    let capacity = output.capacity();
    let (result, counts) = count(|| r.process(chunk, &mut output));
    result.unwrap();
    fed += chunk.len();
    assert_eq!(counts, NONE, "{context}: first process");
    assert_eq!(output.len(), bound, "{context}: first process output");
    assert_eq!(output.capacity(), capacity, "{context}: first process");

    // Steady state, with calls of several sizes. An empty call is one of
    // them.
    for len in [480, 1, 7, 0, 64, 480, 3, 480] {
        let part = &input[..len];
        set_spare_capacity(&mut output, r.max_output_len(len));
        let (before, capacity) = (output.len(), output.capacity());
        let (result, counts) = count(|| r.process(part, &mut output));
        result.unwrap();
        fed += len;
        assert_eq!(counts, NONE, "{context}: process of {len} samples");
        assert!(
            output.len() - before <= r.max_output_len(len),
            "{context}: process of {len} samples exceeds its bound"
        );
        assert_eq!(output.capacity(), capacity, "{context}: process");
    }

    // One more call brings the stream to a multiple of `period`.
    let align = period - fed % period;
    let part = &input[..align];
    set_spare_capacity(&mut output, r.max_output_len(align));
    let (result, counts) = count(|| r.process(part, &mut output));
    result.unwrap();
    assert_eq!(counts, NONE, "{context}: process of {align} samples");

    // `flush`, with exactly its bound to spare.
    let bound = r.max_flush_len();
    set_spare_capacity(&mut output, bound);
    let (before, capacity) = (output.len(), output.capacity());
    let ((), counts) = count(|| r.flush(&mut output));
    assert_eq!(counts, NONE, "{context}: flush");
    assert_eq!(output.len() - before, bound, "{context}: flush tail");
    assert_eq!(output.capacity(), capacity, "{context}: flush");
    assert_eq!(bound == 0, engine == "identity", "{context}: flush bound");

    // A repeated `flush` appends nothing.
    let flushed = output.len();
    let ((), counts) = count(|| r.flush(&mut output));
    assert_eq!(counts, NONE, "{context}: repeated flush");
    assert_eq!(output.len(), flushed, "{context}: repeated flush");

    // A `process` after `flush` is rejected whole.
    let (result, counts) = count(|| r.process(chunk, &mut output));
    assert!(
        matches!(result, Err(ResamplerError::ProcessAfterFlush)),
        "{context}: process after flush must be rejected"
    );
    assert_eq!(counts, NONE, "{context}: rejected process");
    assert_eq!(output.len(), flushed, "{context}: rejected process");

    // `reset`, then the first `process` of the next stream.
    let ((), counts) = count(|| r.reset());
    assert_eq!(counts, NONE, "{context}: reset");

    output.clear();
    let bound = r.max_output_len(chunk.len());
    set_spare_capacity(&mut output, bound);
    let (result, counts) = count(|| r.process(chunk, &mut output));
    result.unwrap();
    assert_eq!(counts, NONE, "{context}: first process after reset");
    assert_eq!(output.len(), bound, "{context}: first process after reset");
}

#[test]
fn process_flush_and_reset_do_not_allocate() {
    // The exact and the general engine each run in both directions.
    assert_no_allocation(48_000, 16_000, "exact");
    assert_no_allocation(44_100, 16_000, "exact");
    assert_no_allocation(16_000, 48_000, "exact");
    assert_no_allocation(44_101, 16_000, "general");
    assert_no_allocation(16_000, 44_101, "general");
    assert_no_allocation(16_000, 16_000, "identity");
}
