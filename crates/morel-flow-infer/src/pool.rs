//! Resident worker thread pool with range fan-out.
//!
//! [`ThreadPool`] spawns `threads - 1` worker threads at construction
//! and keeps them alive until `Drop`; no thread is ever spawned per
//! call. [`ThreadPool::run_ranges`] splits `[0, n)` into at most
//! `threads` contiguous, near-equal ranges and executes the closure
//! once per range — the calling thread participates as one of the
//! executors — blocking until every range has finished.
//!
//! Synchronization is atomic publish + condvar park, tuned for
//! decode-shaped work (dozens of small GEMV dispatches per
//! token, each tens of microseconds): publishing a job writes
//! the job descriptor into atomics and bumps a generation
//! counter with release ordering — no mutex on the dispatch
//! path — and parked counts are tracked so the publisher only
//! pays for a condvar notify when someone is actually parked.
//! An optional bounded spin/yield phase before parking exists
//! (see [`spin_budget`]) but defaults to off: on the shared
//! 4-vCPU VM it measurably hurt decode (spinning workers steal
//! SMT/host CPU from executors still computing), while the
//! condvar wake was already fast relative to a GEMV.
//!
//! Because the caller cannot return (and therefore cannot publish
//! the next generation) until every worker has finished the
//! current one, a slow worker can never observe a stale or skipped
//! job: worst case it wakes late, finds no ranges left, and still
//! accounts for itself in `remaining`.
//!
//! Panics in the closure are caught on whichever thread runs the
//! range, the remaining ranges still execute, and the first panic
//! payload is re-raised on the calling thread after completion, so a
//! panicking job neither deadlocks the pool nor poisons it.
//!
//! Concurrent `run_ranges` calls on the same pool (from different
//! caller threads) are serialized with an internal mutex; nested
//! `run_ranges` from inside a job closure would deadlock and is not
//! supported.

use std::ops::Range;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Spin iterations (each a `spin_loop` pause hint) a worker or the
/// caller waits for the next job / for completion before parking
/// on a condvar. The default covers the serial gap between two
/// decode GEMVs (norm/elementwise/delta sections, tens of
/// microseconds) without burning a core through a long idle.
/// `MOREL_POOL_SPIN` overrides it at pool creation (0 = park
/// immediately, the pre-spin behavior) for tuning on a target host
/// or for A/B measurement; it is read once per pool, not per call.
fn spin_budget() -> u32 {
    match std::env::var("MOREL_POOL_SPIN") {
        Ok(v) => v.parse().unwrap_or(DEFAULT_SPIN),
        Err(_) => DEFAULT_SPIN,
    }
}

/// Yield iterations after the pause-spin expires, before parking.
/// Yielding hands the core to the caller (or competing work on an
/// oversubscribed host) while staying runnable, so the next
/// dispatch is picked up without a futex wake; on a dedicated
/// host it returns almost immediately and behaves like a longer
/// spin. `MOREL_POOL_YIELD` overrides at pool creation.
fn yield_budget() -> u32 {
    match std::env::var("MOREL_POOL_YIELD") {
        Ok(v) => v.parse().unwrap_or(DEFAULT_YIELD),
        Err(_) => DEFAULT_YIELD,
    }
}

// Measured on the 4-vCPU shared VM (medium int4 decode,
// interleaved A/B, medians): parking immediately ~225 tok/s,
// pause-spin 50 ~217, spin 400 + yield 200 ~135-147, spin 2000
// ~123-137, yield-only worse still. Spinning/yielding workers
// steal SMT/host CPU from the executors still computing, and
// the condvar wake on an uncontended host is already fast
// relative to a GEMV. So the default is park-immediately (the
// atomic publish + parked-count notify still removes the old
// mutex from the dispatch path); spin/yield remain env opt-ins
// for a dedicated host with idle physical cores, where they
// should be re-measured before enabling.
const DEFAULT_SPIN: u32 = 0;
const DEFAULT_YIELD: u32 = 0;

/// Type-erased job closure split into its two pointer words so it
/// can travel through atomics. The raw pointer is only
/// dereferenced by pool workers (and the caller) while the
/// publishing `run_ranges` call is blocked waiting for completion,
/// which is what keeps the borrowed closure alive; see the SAFETY
/// note in `run_ranges`.
#[derive(Clone, Copy)]
struct JobPtr(*const (dyn Fn(Range<usize>) + Sync + 'static));

// SAFETY: JobPtr is shared between the caller and worker threads only
// for the duration of one blocking run_ranges call. The pointee is
// `Sync`, so concurrent calls through it are sound, and the blocking
// completion protocol guarantees no worker touches it after
// run_ranges returns (see module docs).
unsafe impl Send for JobPtr {}
unsafe impl Sync for JobPtr {}

impl JobPtr {
    fn to_words(self) -> [usize; 2] {
        // SAFETY: a fat pointer is exactly two words (data +
        // vtable); transmuting to/from [usize; 2] preserves both.
        unsafe { std::mem::transmute(self.0) }
    }
    fn from_words(words: [usize; 2]) -> Self {
        // SAFETY: inverse of to_words; words came from a live
        // JobPtr published for the current generation.
        JobPtr(unsafe { std::mem::transmute(words) })
    }
}

/// Hot atomics each get their own cache line: workers spin-load
/// `generation` while the caller claims ranges and workers count
/// down `remaining`; sharing a line would ping-pong it between
/// cores on every claim/completion (measured: it made spinning
/// slower than parking on the shared VM).
#[repr(align(64))]
struct PaddedU64(AtomicU64);
#[repr(align(64))]
struct PaddedUsize(AtomicUsize);

struct Inner {
    /// Bumped on every published job and on shutdown (release);
    /// workers acquire-load it before reading the job descriptor.
    generation: PaddedU64,
    /// Current job closure words, valid while `generation` is
    /// being served. Written before the generation bump.
    job_words: [AtomicUsize; 2],
    /// Total index count `n` and number of ranges for the job.
    n: AtomicUsize,
    parts: AtomicUsize,
    /// Workers with index < this participate in the job; the
    /// rest observe the generation and go back to waiting
    /// without claiming or accounting. Lets small matrices run
    /// on a subset of executors instead of waking everyone.
    active_workers: AtomicUsize,
    /// Next range index to hand out (fetch_add claim).
    next_part: PaddedUsize,
    /// Workers that have not yet finished the current generation.
    remaining: PaddedUsize,
    /// First panic payload captured from any range of the job.
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    shutdown: AtomicBool,
    /// Workers currently parked (or about to park) on `work_cv`;
    /// the publisher notifies only when this is non-zero.
    parked_workers: PaddedUsize,
    /// Caller is parked (or about to park) on `done_cv`.
    caller_parked: AtomicBool,
    /// Guards the park handshake: a parker re-checks its condition
    /// under this lock before waiting, and a notifier takes the
    /// lock before notifying, so no wakeup can be missed between
    /// the check and the wait.
    park_mutex: Mutex<()>,
    /// Workers wait here for a new generation / shutdown.
    work_cv: Condvar,
    /// The caller waits here for `remaining == 0`.
    done_cv: Condvar,
    /// Serializes concurrent run_ranges calls.
    run_mutex: Mutex<()>,
    spin: u32,
    yields: u32,
}

/// Contiguous near-equal split of `[0, n)` into `parts` ranges;
/// range `i` is returned. Ranges are disjoint and cover `[0, n)`.
fn part_range(n: usize, parts: usize, i: usize) -> Range<usize> {
    let base = n / parts;
    let rem = n % parts;
    let start = i * base + i.min(rem);
    let len = base + usize::from(i < rem);
    start..start + len
}

/// Claim the next unclaimed range of the current job, if any.
fn claim_range(inner: &Inner) -> Option<(JobPtr, Range<usize>)> {
    let parts = inner.parts.load(Ordering::Relaxed);
    let i = inner.next_part.0.fetch_add(1, Ordering::Relaxed);
    if i >= parts {
        return None;
    }
    let n = inner.n.load(Ordering::Relaxed);
    let job = JobPtr::from_words([
        inner.job_words[0].load(Ordering::Relaxed),
        inner.job_words[1].load(Ordering::Relaxed),
    ]);
    Some((job, part_range(n, parts, i)))
}

/// Run one claimed range, capturing (not propagating) any panic so
/// the completion accounting in `remaining` always runs.
fn run_claimed(inner: &Inner, job: JobPtr, range: Range<usize>) {
    // SAFETY: job points at the closure borrowed by the blocked
    // run_ranges caller; it stays alive and `Sync` until every range
    // of this generation has finished, which includes this one.
    let f = unsafe { &*job.0 };
    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| f(range))) {
        let mut panic = inner.panic.lock().unwrap();
        if panic.is_none() {
            *panic = Some(payload);
        }
    }
}

fn worker_loop(inner: Arc<Inner>, index: usize) {
    let mut seen_generation = 0u64;
    loop {
        // Spin briefly for the next generation, then park.
        let mut generation = inner.generation.0.load(Ordering::Acquire);
        let mut spins = 0u32;
        while generation == seen_generation
            && !inner.shutdown.load(Ordering::Acquire)
            && spins < inner.spin
        {
            std::hint::spin_loop();
            spins += 1;
            generation = inner.generation.0.load(Ordering::Acquire);
        }
        let mut yields = 0u32;
        while generation == seen_generation
            && !inner.shutdown.load(Ordering::Acquire)
            && yields < inner.yields
        {
            std::thread::yield_now();
            yields += 1;
            generation = inner.generation.0.load(Ordering::Acquire);
        }
        if generation == seen_generation && !inner.shutdown.load(Ordering::Acquire) {
            // Park. Register as parked and re-check the generation
            // under the park lock; the publisher bumps the
            // generation before checking `parked_workers`, and
            // takes the park lock before notifying, so either we
            // observe the new generation here or the publisher
            // observes us parked and wakes us — never neither.
            inner.parked_workers.0.fetch_add(1, Ordering::AcqRel);
            let mut guard = inner.park_mutex.lock().unwrap();
            while inner.generation.0.load(Ordering::Acquire) == seen_generation
                && !inner.shutdown.load(Ordering::Acquire)
            {
                guard = inner.work_cv.wait(guard).unwrap();
            }
            drop(guard);
            inner.parked_workers.0.fetch_sub(1, Ordering::AcqRel);
            generation = inner.generation.0.load(Ordering::Acquire);
        }
        if inner.shutdown.load(Ordering::Acquire) {
            return;
        }
        seen_generation = generation;
        if index >= inner.active_workers.load(Ordering::Acquire) {
            // Not part of this job's executor subset: do not
            // claim ranges or touch `remaining` (the caller only
            // waits for the active subset).
            continue;
        }
        // Drain ranges; a fast worker may claim more than one
        // while a slow one claims none — completion accounting is
        // per worker (`remaining`), not per range.
        while let Some((job, range)) = claim_range(&inner) {
            run_claimed(&inner, job, range);
        }
        if inner.remaining.0.fetch_sub(1, Ordering::AcqRel) == 1 {
            // Last worker out: wake the caller if it parked.
            if inner.caller_parked.load(Ordering::Acquire) {
                let _guard = inner.park_mutex.lock().unwrap();
                inner.done_cv.notify_one();
            }
        }
    }
}

/// A resident thread pool; see the module docs for the execution and
/// synchronization model.
pub struct ThreadPool {
    inner: Arc<Inner>,
    workers: Vec<JoinHandle<()>>,
    threads: usize,
}

impl ThreadPool {
    /// Create a pool with `threads` executors in total (the calling
    /// thread of [`run_ranges`](Self::run_ranges) counts as one, so
    /// `threads - 1` worker threads are spawned and kept resident).
    /// `threads == 0` is clamped to 1 (no workers; everything runs
    /// on the caller). Panics if the OS refuses to spawn a worker.
    pub fn new(threads: usize) -> Self {
        let threads = threads.max(1);
        let inner = Arc::new(Inner {
            generation: PaddedU64(AtomicU64::new(0)),
            job_words: [AtomicUsize::new(0), AtomicUsize::new(0)],
            n: AtomicUsize::new(0),
            parts: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            next_part: PaddedUsize(AtomicUsize::new(0)),
            remaining: PaddedUsize(AtomicUsize::new(0)),
            panic: Mutex::new(None),
            shutdown: AtomicBool::new(false),
            parked_workers: PaddedUsize(AtomicUsize::new(0)),
            caller_parked: AtomicBool::new(false),
            park_mutex: Mutex::new(()),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            run_mutex: Mutex::new(()),
            spin: spin_budget(),
            yields: yield_budget(),
        });
        let mut workers = Vec::with_capacity(threads - 1);
        for i in 0..threads - 1 {
            let inner = Arc::clone(&inner);
            let handle = std::thread::Builder::new()
                .name(format!("morel-flow-infer-pool-{i}"))
                .spawn(move || worker_loop(inner, i))
                .expect("failed to spawn ThreadPool worker");
            workers.push(handle);
        }
        ThreadPool {
            inner,
            workers,
            threads,
        }
    }

    /// Total executor count (workers + the calling thread).
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Split `[0, n)` into at most `threads` contiguous ranges and
    /// run `f` once per range, in parallel across the pool and the
    /// calling thread, blocking until all ranges complete.
    ///
    /// `f` may be called from any pool thread (including the caller)
    /// and must be `Sync`; ranges are disjoint and together cover
    /// `[0, n)` exactly once. With `n == 0` or a single-threaded
    /// pool, `f` runs once on the caller (or not at all for
    /// `n == 0`). If `f` panics on any range, the other ranges still
    /// run to completion and the panic is then re-raised here.
    pub fn run_ranges(&self, n: usize, f: &(dyn Fn(Range<usize>) + Sync)) {
        self.run_ranges_limited(n, self.threads, f);
    }

    /// [`run_ranges`](Self::run_ranges) with at most `max_parts`
    /// executors (caller included). Small jobs on a wide pool
    /// often run faster on a subset: waking every worker costs
    /// more than the extra parallelism saves, and idle workers
    /// stay parked instead of competing for SMT/host CPU.
    pub fn run_ranges_limited(
        &self,
        n: usize,
        max_parts: usize,
        f: &(dyn Fn(Range<usize>) + Sync),
    ) {
        if n == 0 {
            return;
        }
        let parts = self.threads.min(n).min(max_parts.max(1));
        if parts == 1 {
            f(0..n);
            return;
        }
        let inner = &self.inner;
        // Serialize concurrent callers so generations never interleave.
        // Poison-tolerant: a previous caller's re-raised job panic
        // must not wedge the pool.
        let run_guard = inner
            .run_mutex
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // SAFETY (lifetime): erasing the closure's borrow lifetime
        // to 'static in the raw pointer is sound because this call
        // blocks below until `remaining == 0`, i.e. until every
        // worker has finished touching the pointer. The closure
        // therefore outlives every use of the pointer.
        let job_ptr: *const (dyn Fn(Range<usize>) + Sync + '_) = f;
        let job_ptr: *const (dyn Fn(Range<usize>) + Sync + 'static) =
            unsafe { std::mem::transmute(job_ptr) };
        let words = JobPtr(job_ptr).to_words();
        inner.job_words[0].store(words[0], Ordering::Relaxed);
        inner.job_words[1].store(words[1], Ordering::Relaxed);
        inner.n.store(n, Ordering::Relaxed);
        inner.parts.store(parts, Ordering::Relaxed);
        inner.active_workers.store(parts - 1, Ordering::Relaxed);
        inner.next_part.0.store(0, Ordering::Relaxed);
        inner.remaining.0.store(parts - 1, Ordering::Relaxed);
        // Publish: release-store pairs with the workers' acquire
        // load, making the descriptor writes above visible.
        inner.generation.0.fetch_add(1, Ordering::Release);
        if inner.parked_workers.0.load(Ordering::Acquire) > 0 {
            let _guard = inner.park_mutex.lock().unwrap();
            inner.work_cv.notify_all();
        }
        // The caller participates as one of the executors.
        while let Some((job, range)) = claim_range(inner) {
            run_claimed(inner, job, range);
        }
        // Spin briefly for the workers, then park.
        let mut spins = 0u32;
        while inner.remaining.0.load(Ordering::Acquire) > 0 && spins < inner.spin {
            std::hint::spin_loop();
            spins += 1;
        }
        let mut yields = 0u32;
        while inner.remaining.0.load(Ordering::Acquire) > 0 && yields < inner.yields {
            std::thread::yield_now();
            yields += 1;
        }
        if inner.remaining.0.load(Ordering::Acquire) > 0 {
            inner.caller_parked.store(true, Ordering::Release);
            let mut guard = inner.park_mutex.lock().unwrap();
            while inner.remaining.0.load(Ordering::Acquire) > 0 {
                guard = inner.done_cv.wait(guard).unwrap();
            }
            drop(guard);
            inner.caller_parked.store(false, Ordering::Release);
        }
        let panic = inner.panic.lock().unwrap().take();
        // Release the run lock before re-raising so the panic does
        // not poison it for the next caller.
        drop(run_guard);
        if let Some(payload) = panic {
            resume_unwind(payload);
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Release);
        self.inner.generation.0.fetch_add(1, Ordering::Release);
        {
            let _guard = self.inner.park_mutex.lock().unwrap();
            self.inner.work_cv.notify_all();
        }
        for worker in self.workers.drain(..) {
            // A worker only panics if a job closure panicked outside
            // run_claimed's catch_unwind, which cannot happen; ignore
            // the result so Drop itself never panics.
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn covers_every_index_exactly_once() {
        for threads in [1usize, 2, 4, 8] {
            let pool = ThreadPool::new(threads);
            assert_eq!(pool.threads(), threads);
            for n in [0usize, 1, 2, 3, 7, 64, 1000, 100_003] {
                let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                pool.run_ranges(n, &|range| {
                    for i in range {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(
                    hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                    "threads={threads} n={n}"
                );
            }
        }
    }

    #[test]
    fn ranges_are_contiguous_and_bounded() {
        let pool = ThreadPool::new(4);
        let seen = Mutex::new(Vec::new());
        pool.run_ranges(10, &|range| {
            seen.lock().unwrap().push(range);
        });
        let mut ranges = seen.into_inner().unwrap();
        ranges.sort_by_key(|r| r.start);
        assert!(ranges.len() <= 4);
        let mut expect = 0;
        for r in &ranges {
            assert_eq!(r.start, expect);
            assert!(!r.is_empty());
            expect = r.end;
        }
        assert_eq!(expect, 10);
    }

    #[test]
    fn many_sequential_jobs_and_clean_drop() {
        let counter = AtomicUsize::new(0);
        {
            let pool = ThreadPool::new(4);
            for round in 0..200 {
                let n = 1 + (round * 37) % 5000;
                pool.run_ranges(n, &|range| {
                    counter.fetch_add(range.len(), Ordering::Relaxed);
                });
            }
        } // Drop must join workers promptly, not hang.
        let expected: usize = (0..200).map(|r| 1 + (r * 37) % 5000).sum();
        assert_eq!(counter.load(Ordering::Relaxed), expected);
    }

    #[test]
    fn zero_threads_clamps_to_one() {
        let pool = ThreadPool::new(0);
        assert_eq!(pool.threads(), 1);
        let counter = AtomicUsize::new(0);
        pool.run_ranges(5, &|range| {
            counter.fetch_add(range.len(), Ordering::Relaxed);
        });
        assert_eq!(counter.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn actually_runs_in_parallel() {
        // With 4 executors and a barrier of 4 inside the job, this
        // only completes if ranges really execute concurrently.
        use std::sync::Barrier;
        let pool = ThreadPool::new(4);
        let barrier = Barrier::new(4);
        pool.run_ranges(4, &|_range| {
            barrier.wait();
        });
    }

    #[test]
    fn panic_in_job_propagates_and_pool_survives() {
        let pool = ThreadPool::new(4);
        let counter = AtomicUsize::new(0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.run_ranges(1000, &|range| {
                if range.contains(&500) {
                    panic!("boom");
                }
                counter.fetch_add(range.len(), Ordering::Relaxed);
            });
        }));
        assert!(result.is_err());
        // Pool is still usable after a panicking job.
        pool.run_ranges(10, &|range| {
            counter.fetch_add(range.len(), Ordering::Relaxed);
        });
        assert!(counter.load(Ordering::Relaxed) >= 10);
    }

    #[test]
    fn limited_parts_cover_and_interleave_with_full() {
        // Subset-executor jobs must cover every index exactly
        // once and interleave cleanly with full-pool jobs (a
        // worker skipped by one job must serve the next).
        let pool = ThreadPool::new(4);
        let counter = AtomicUsize::new(0);
        for round in 0..300 {
            let max_parts = [1usize, 2, 3, 4, 100][round % 5];
            let n = 1 + (round * 37) % 5000;
            pool.run_ranges_limited(n, max_parts, &|range| {
                counter.fetch_add(range.len(), Ordering::Relaxed);
            });
        }
        let expected: usize = (0..300).map(|r| 1 + (r * 37) % 5000).sum();
        assert_eq!(counter.load(Ordering::Relaxed), expected);
    }

    #[test]
    fn concurrent_callers_serialize() {
        let pool = Arc::new(ThreadPool::new(4));
        let counter = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let pool = Arc::clone(&pool);
            let counter = Arc::clone(&counter);
            handles.push(std::thread::spawn(move || {
                for _ in 0..50 {
                    pool.run_ranges(100, &|range| {
                        counter.fetch_add(range.len(), Ordering::Relaxed);
                    });
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(counter.load(Ordering::Relaxed), 4 * 50 * 100);
    }
}
