//! Threads that share the jobs of one call, and wait for the next call when it is done.
//!
//! Calls may overlap: each borrows idle threads, and starts new ones when too few are idle.
//! Like Accelerate and OpenMP, none of this survives a `fork` without an `exec`.

use crate::blas;
use crate::cpu::FEW_ROWS_THREADS;
use crate::ops::MAX_ROWS;
#[cfg(target_arch = "aarch64")]
use crate::ops::TOGETHER;
use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

/// Scratch memory that a thread keeps between calls, in lines of 64 bytes: 4 MiB.
const KEPT_LINES: usize = 1 << 16;

static IDLE: Mutex<Vec<Arc<Worker>>> = Mutex::new(Vec::new());

struct Worker {
    thread: Thread,
    /// The call it should join. Whoever swaps it out has it: the worker, or the caller when
    /// nothing is left to do.
    call: AtomicPtr<Call<'static>>,
}

struct Call<'a> {
    job: &'a (dyn Fn(usize, Scratch) + Sync),
    jobs: usize,
    next: AtomicUsize,
    scratch: usize,
    helpers: AtomicUsize,
    caller: Thread,
}

/// Runs `job` for each of 0..jobs, in any order, on up to `threads` threads including this
/// one. Each has `scratch` floats of memory to itself.
pub fn share(threads: usize, jobs: usize, scratch: usize, job: impl Fn(usize, Scratch) + Sync) {
    let helpers = threads.min(jobs).saturating_sub(1);
    with_helpers(helpers, jobs, scratch, &job, |call| call.work());
}

/// Has `helpers` threads work on a call while this one does `mine`, after which no job may be
/// left to start.
fn with_helpers(
    helpers: usize,
    jobs: usize,
    scratch: usize,
    job: &(dyn Fn(usize, Scratch) + Sync),
    mine: impl FnOnce(&Call),
) {
    let call = Call {
        job,
        jobs,
        next: AtomicUsize::new(0),
        scratch,
        helpers: AtomicUsize::new(helpers),
        caller: thread::current(),
    };
    let team = borrow_workers(helpers);
    for worker in &team {
        worker
            .call
            .store((&raw const call).cast_mut().cast(), Release);
        worker.thread.unpark();
    }
    let before = blas::use_one_thread();
    mine(&call);
    blas::restore_threading(before);
    // No job is left, so those that have not woken up yet need not.
    for worker in &team {
        if !worker.call.swap(std::ptr::null_mut(), AcqRel).is_null() {
            call.helpers.fetch_sub(1, AcqRel);
        }
    }
    let left = || call.helpers.load(Acquire) == 0;
    if !look(left) {
        wait_until(left);
    }
    IDLE.lock().unwrap().extend(team);
}

/// How long a thread of a crew looks for the next round before it sleeps. Waking it up takes
/// about as long as a round of one query row does.
const LOOK: Duration = Duration::from_micros(50);

/// Threads that stay awake through the many short steps of one call, which take some 5 to 50
/// microseconds each: less than it takes to wake a thread up.
pub struct Crew<'a> {
    rounds: Option<&'a Rounds>,
    pub threads: usize,
}

/// Runs `main` on this thread, with a crew of `threads` that includes it. The others have
/// `scratch` floats each.
pub fn with_crew(threads: usize, scratch: usize, main: impl FnOnce(&Crew)) {
    if threads <= 1 {
        return main(&Crew::ALONE);
    }
    let rounds = Rounds::default();
    let serve = |_: usize, scratch: Scratch| rounds.serve(scratch);
    with_helpers(threads - 1, threads - 1, scratch, &serve, |_| {
        main(&Crew {
            rounds: Some(&rounds),
            threads,
        });
        rounds.ticket.store(CLOSED, SeqCst);
        rounds.wake();
    });
}

impl Crew<'_> {
    pub const ALONE: Crew<'static> = Crew {
        rounds: None,
        threads: 1,
    };

    /// Runs `job` for each of 0..jobs, in any order, and returns when all are done. This
    /// thread's jobs get `scratch`. Only the thread that runs `with_crew`'s `main` may call it.
    pub fn share(&self, jobs: usize, scratch: Scratch, job: impl Fn(usize, Scratch) + Sync) {
        match self.rounds {
            Some(rounds) if jobs > 1 => rounds.run(jobs, scratch, &job),
            _ => (0..jobs).for_each(|j| job(j, scratch)),
        }
    }
}

type Job<'a> = &'a (dyn Fn(usize, Scratch) + Sync);

/// The rounds of a crew, one after another. Nobody waits for a thread that has yet to arrive.
#[derive(Default)]
struct Rounds {
    /// The round, its number of jobs and the next one of them. Whoever adds 1 to it while
    /// there is a next one has that job, and the round then can't end before it is done.
    ticket: Line128<AtomicU64>,
    done: Line128<AtomicUsize>,
    job: UnsafeCell<Option<Job<'static>>>,
    /// Those that sleep until the next round or the end of this one.
    sleepers: Mutex<Vec<Thread>>,
    sleeping: AtomicUsize,
}
// Safety: only the holder of a job reads `job`, and it changes only while there is none.
unsafe impl Sync for Rounds {}

/// Keeps what other threads write out of a line, which has 128 bytes on Apple's CPUs.
#[derive(Default)]
#[repr(align(128))]
struct Line128<T>(T);
impl<T> std::ops::Deref for Line128<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

/// A bit of the ticket: no round follows.
const CLOSED: u64 = 1 << 63;
const JOBS: u32 = 16;
const MOST_JOBS: u64 = (1 << JOBS) - 1;

fn has_job(ticket: u64) -> bool {
    ticket & MOST_JOBS < ticket >> JOBS & MOST_JOBS
}

impl Rounds {
    fn run(&self, jobs: usize, scratch: Scratch, job: Job) {
        assert!(jobs < 1 << (JOBS - 1), "too many jobs for a round");
        // Safety: this returns only when every job is done, and nobody reads it after.
        unsafe { *self.job.get() = Some(std::mem::transmute::<Job<'_>, Job<'static>>(job)) };
        self.done.store(0, Relaxed);
        let round = (self.ticket.load(Relaxed) >> (2 * JOBS)) + 1;
        self.ticket
            .store(round << (2 * JOBS) | (jobs as u64) << JOBS, SeqCst);
        self.wake();
        self.take_jobs(scratch);
        self.wait(|| self.done.load(SeqCst) == jobs);
    }

    fn take_jobs(&self, scratch: Scratch) {
        while has_job(self.ticket.load(Relaxed)) {
            let ticket = self.ticket.fetch_add(1, AcqRel);
            if !has_job(ticket) {
                return;
            }
            // Safety: see `ticket`.
            let job = unsafe { (*self.job.get()).unwrap() };
            job((ticket & MOST_JOBS) as usize, scratch);
            let jobs = ticket >> JOBS & MOST_JOBS;
            if self.done.fetch_add(1, SeqCst) + 1 == jobs as usize {
                self.wake();
            }
        }
    }

    fn serve(&self, scratch: Scratch) {
        loop {
            self.take_jobs(scratch);
            if self.ticket.load(Acquire) & CLOSED != 0 {
                return;
            }
            self.wait(|| {
                let ticket = self.ticket.load(SeqCst);
                ticket & CLOSED != 0 || has_job(ticket)
            });
        }
    }

    fn wait(&self, ready: impl Fn() -> bool) {
        if look(&ready) {
            return;
        }
        loop {
            let mut sleepers = self.sleepers.lock().unwrap();
            sleepers.push(thread::current());
            self.sleeping.store(sleepers.len(), SeqCst);
            drop(sleepers);
            // Whoever makes it ready after this sees that someone sleeps.
            if ready() {
                return;
            }
            thread::park();
            if ready() {
                return;
            }
        }
    }

    fn wake(&self) {
        if self.sleeping.load(SeqCst) == 0 {
            return;
        }
        let sleepers = {
            let mut sleepers = self.sleepers.lock().unwrap();
            self.sleeping.store(0, SeqCst);
            std::mem::take(&mut *sleepers)
        };
        sleepers.iter().for_each(Thread::unpark);
    }
}

/// Whether it got ready within `LOOK`.
fn look(ready: impl Fn() -> bool) -> bool {
    for _ in 0..64 {
        if ready() {
            return true;
        }
        std::hint::spin_loop();
    }
    let start = Instant::now();
    while start.elapsed() < LOOK {
        for _ in 0..16 {
            if ready() {
                return true;
            }
            std::hint::spin_loop();
        }
    }
    ready()
}

/// Has the system clear the pages of buffers that all threads are about to write to, each
/// thread its own. Keys lie by channel, so that the threads write to the same pages, and all
/// of them would clear every new page: a tenth of a fit of 1,000 rows, and with 32 threads a
/// third of TabDPT's. Pages that are there already keep what they hold.
/// SurvivalPFN's keys are too small for it: its fit of 1,000 rows took a third longer.
#[cfg(target_arch = "x86_64")]
pub unsafe fn clear_pages(threads: usize, buffers: [*const f32; 2], floats: usize) {
    unsafe extern "C" {
        fn madvise(at: *mut std::ffi::c_void, bytes: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    const MADV_POPULATE_WRITE: i32 = 23;
    const PAGE: usize = 1 << 12;
    const PART: usize = 1 << 21;
    // A unit of a fit must stay short, also where it clears the pages of a whole layer: 32 MiB take
    // a thread 11 ms.
    if 2 * 4 * floats > threads * (32 << 20) {
        return;
    }
    let shared = Shared::new(buffers);
    let ends = |at: *const f32| {
        let (from, to) = (at.addr(), at.addr() + 4 * floats);
        (from.next_multiple_of(PAGE), to / PAGE * PAGE)
    };
    // Older kernels refuse, and then the pages are cleared as they are written to.
    let advise = |at: *const f32, from: usize, to: usize, advice| {
        if from < to {
            let at = at.wrapping_byte_add(from - at.addr());
            unsafe { madvise(at.cast_mut().cast(), to - from, advice) };
        }
    };
    for at in buffers {
        let (from, to) = ends(at);
        advise(
            at,
            from.next_multiple_of(PART),
            to / PART * PART,
            MADV_HUGEPAGE,
        );
    }
    // Parts end where large pages do, so that no two threads clear the same one.
    let parts = (4 * floats).div_ceil(PART) + 1;
    share(threads, 2 * parts, 0, |j, _| {
        let at = shared.get()[j / parts];
        let (from, to) = ends(at);
        let part = (from / PART + j % parts) * PART;
        advise(
            at,
            part.max(from),
            (part + PART).min(to),
            MADV_POPULATE_WRITE,
        );
    });
}
#[cfg(target_arch = "aarch64")]
pub unsafe fn clear_pages(_: usize, _: [*const f32; 2], _: usize) {}

/// Fewer query rows than this per thread cost more to share than they save: BLAS copies the
/// weights for every block of rows.
const MIN_ROWS: usize = 16;

/// Shares the query rows of all passes, a pass being an estimator with keys of its own: runs
/// `job(block, scratch)`. Every thread takes its rows through the whole network, since they do
/// not read each other. `scratch` is for one block of so many rows.
pub fn share_queries(
    threads: usize,
    passes: usize,
    rows: usize,
    scratch: impl Fn(usize) -> usize,
    job: impl Fn(Queries, Scratch) + Sync,
) {
    let teams = most_teams(threads, passes, rows);
    share_queries_of(teams, threads, passes, rows, scratch, job);
}

/// Teams of `share_queries`.
pub fn most_teams(threads: usize, passes: usize, rows: usize) -> usize {
    // Reading a pass's keys is worth a thread even for one row.
    threads.min((passes * rows / MIN_ROWS).max(passes)).max(1)
}

/// Teams for a network whose crews share every step between `heads` heads, for
/// `share_queries_of`. On x86, a thread that takes few rows through the network mostly waits
/// for the keys and weights, which its crew would read once. On a Xeon 6438M with 5,000
/// context rows, 96 rows took 50 ms with 8 threads and take 30, and with 16 threads 34 and 19.
pub fn teams_with_crews(threads: usize, heads: usize, passes: usize, rows: usize) -> usize {
    /// From so many rows on, a thread does as well alone.
    const ENOUGH: usize = 32;
    /// Rows that make up for a team's reading.
    const TEAM_ROWS: usize = 64;
    let most = most_teams(threads, passes, rows);
    if passes * rows >= ENOUGH * threads {
        return most;
    }
    let fewest = (passes * rows / TEAM_ROWS)
        .max(passes)
        .max(threads.div_ceil(FEW_ROWS_THREADS));
    // No thread is left over, and none of a crew has more heads than the others: 2 crews of 6
    // took a quarter longer than 12 threads alone.
    (fewest..most)
        .find(|teams| threads.is_multiple_of(*teams) && heads.is_multiple_of(threads / teams))
        .unwrap_or(most)
}

/// `share_queries` with so many teams, which have as many threads each.
pub fn share_queries_of(
    teams: usize,
    threads: usize,
    passes: usize,
    rows: usize,
    scratch: impl Fn(usize) -> usize,
    job: impl Fn(Queries, Scratch) + Sync,
) {
    if passes * rows == 0 {
        return;
    }
    let block = block_of_rows(teams, passes, rows);
    let blocks = rows.div_ceil(block);
    share(teams, passes * blocks, scratch(block), |j, scratch| {
        let first = j % blocks * block;
        let queries = Queries {
            pass: j / blocks,
            first,
            rows: block.min(rows - first),
            threads: threads / teams,
        };
        job(queries, scratch);
    });
}

/// Rows per block of `share_queries`.
#[cfg(target_arch = "aarch64")]
fn block_of_rows(teams: usize, passes: usize, rows: usize) -> usize {
    // Many threads finish closer together with smaller blocks, and few do better with the
    // weights read less often.
    let most = if teams > 4 { MAX_ROWS / 2 } else { MAX_ROWS };
    let block = (passes * rows).div_ceil(teams).min(rows).min(most);
    if block > TOGETHER {
        block.next_multiple_of(TOGETHER)
    } else {
        block
    }
}

/// Rows per block of `share_queries`: those with which the busiest thread is done first, if
/// all blocks take equally long. Whole multiples of `TOGETHER` left the last thread 4 of 256
/// rows and the others 36, and all of them waited for a tenth block of 1,200 rows.
#[cfg(target_arch = "x86_64")]
fn block_of_rows(teams: usize, passes: usize, rows: usize) -> usize {
    even_block(teams, passes, rows, MAX_ROWS)
}

/// `block_of_rows`, with up to `most` rows.
#[cfg(target_arch = "x86_64")]
fn even_block(teams: usize, passes: usize, rows: usize, most: usize) -> usize {
    /// Reading the keys and weights takes a block about as long as so many rows do.
    const READING: usize = 24;
    let fewest = rows.div_ceil(most);
    // One of these gives every thread as many blocks as the others.
    (fewest..fewest + teams)
        .map(|blocks| rows.div_ceil(blocks))
        .min_by_key(|block| {
            let blocks = passes * rows.div_ceil(*block);
            blocks.div_ceil(teams) * (block + READING)
        })
        .unwrap()
}

/// Rows per job of a fit's step that takes rows through a whole layer, `most` at most. As even
/// as those of a predict: 1,064 rows in jobs of 32 had 32 threads wait for two more jobs.
#[cfg(target_arch = "x86_64")]
pub fn fit_block(threads: usize, passes: usize, rows: usize, most: usize) -> usize {
    even_block(threads.max(1), passes, rows, most.min(MAX_ROWS))
}

/// Some rows of one pass.
#[derive(Clone, Copy)]
pub struct Queries {
    pub pass: usize,
    pub first: usize,
    pub rows: usize,
    /// How many threads these rows have, for `ops::attend` to use.
    pub threads: usize,
}

fn borrow_workers(count: usize) -> Vec<Arc<Worker>> {
    if count == 0 {
        return Vec::new();
    }
    let mut idle = IDLE.lock().unwrap();
    let from = idle.len().saturating_sub(count);
    let mut team = idle.split_off(from);
    drop(idle);
    team.resize_with(count, start_worker);
    team
}

fn start_worker() -> Arc<Worker> {
    let (send, receive) = std::sync::mpsc::channel::<Arc<Worker>>();
    let handle = thread::Builder::new()
        .name("crake".into())
        .spawn(move || {
            blas::use_one_thread();
            let me = receive.recv().unwrap();
            loop {
                wait_until(|| !me.call.load(Relaxed).is_null());
                let call = me.call.swap(std::ptr::null_mut(), AcqRel);
                // Safety: `share` keeps the call alive until every helper has left it.
                let Some(call) = (unsafe { call.as_ref() }) else {
                    continue;
                };
                call.work();
                let caller = call.caller.clone();
                call.helpers.fetch_sub(1, AcqRel);
                caller.unpark();
            }
        })
        .expect("the system refused a thread");
    let worker = Arc::new(Worker {
        thread: handle.thread().clone(),
        call: AtomicPtr::default(),
    });
    send.send(worker.clone()).unwrap();
    worker
}

/// Sleeps at once: looking for a while first made neither fits nor predicts faster.
fn wait_until(done: impl Fn() -> bool) {
    while !done() {
        thread::park();
    }
}

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Line(#[allow(dead_code)] [f32; 16]);

thread_local! {
    static KEPT: Cell<Vec<Line>> = const { Cell::new(Vec::new()) };
}

impl Call<'_> {
    fn work(&self) {
        let mut memory = KEPT.take();
        memory.reserve(self.scratch.div_ceil(16));
        let scratch = Scratch {
            at: memory.as_mut_ptr().cast(),
            left: self.scratch,
        };
        loop {
            let j = self.next.fetch_add(1, Relaxed);
            if j >= self.jobs {
                break;
            }
            (self.job)(j, scratch);
        }
        if memory.capacity() <= KEPT_LINES {
            KEPT.set(memory);
        }
    }
}

/// Uninitialised memory for a job. A copy hands out the same memory again: pass one to a
/// step whose results are elsewhere.
#[derive(Clone, Copy)]
pub struct Scratch {
    at: *mut f32,
    left: usize,
}

impl Scratch {
    pub fn take(&mut self, floats: usize) -> *mut f32 {
        assert!(
            floats <= self.left,
            "the network asked for too little scratch"
        );
        let at = self.at;
        self.left -= floats;
        // Safety: within the memory, as just checked.
        self.at = unsafe { at.add(floats) };
        at
    }
}

/// A pointer that threads may share, since each job writes only its own part.
#[derive(Clone, Copy)]
pub struct Shared<P>(P);
unsafe impl<P> Sync for Shared<P> {}
impl<P: Copy> Shared<P> {
    pub fn new(p: P) -> Self {
        Self(p)
    }
    /// A method, so that closures capture the wrapper and not the pointer.
    pub fn get(&self) -> P {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_get_even_blocks_of_rows() {
        for (teams, passes, rows, block) in [
            (8, 1, 256, 32),
            (8, 1, 1024, 128),
            (8, 1, 1200, 75),
            (1, 1, 1, 1),
            (8, 8, 100, 100),
            (4, 1, 64, 16),
        ] {
            #[cfg(target_arch = "x86_64")]
            assert_eq!(block_of_rows(teams, passes, rows), block);
            assert!(block_of_rows(teams, passes, rows) <= MAX_ROWS, "{block}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn few_rows_have_crews_and_many_a_thread_each() {
        for (threads, passes, rows, teams) in [
            (1, 1, 1, 1),
            (8, 1, 1, 1),
            (8, 1, 32, 1),
            (8, 1, 96, 1),
            (8, 1, 128, 2),
            (8, 1, 200, 4),
            (8, 1, 256, 8),
            (12, 1, 96, 3),
            (16, 1, 32, 2),
            (16, 1, 256, 4),
            (32, 1, 32, 2),
            (8, 4, 1, 4),
            (8, 5, 1, 5),
            (8, 5, 40, 8),
            (8, 16, 1, 8),
        ] {
            let got = teams_with_crews(threads, 8, passes, rows);
            assert_eq!(got, teams, "{threads} threads, {passes} x {rows} rows");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn threads_get_even_jobs_of_a_fit() {
        for (threads, passes, rows, most, block) in [
            (32, 1, 1064, MAX_ROWS, 34),
            (8, 1, 1000, MAX_ROWS, 125),
            (8, 1, 1000, 73, 63),
            (8, 8, 1000, MAX_ROWS, 125),
            (8, 1, 1, MAX_ROWS, 1),
        ] {
            assert_eq!(fit_block(threads, passes, rows, most), block);
        }
    }

    #[test]
    fn a_crew_runs_every_job_of_every_round_once() {
        thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    for call in 0..300 {
                        let mut own = vec![0.0f32; 64];
                        let own = Shared::new(own.as_mut_ptr());
                        with_crew(1 + call % 7, 64, |crew| {
                            for round in 0..50 {
                                if round % 25 == 24 {
                                    // Some of them fall asleep, or arrive only now.
                                    thread::sleep(Duration::from_micros(call as u64 % 100));
                                }
                                let jobs = round % 11;
                                let runs: Vec<AtomicUsize> = (0..jobs).map(|_| 0.into()).collect();
                                let scratch = Scratch {
                                    at: own.get(),
                                    left: 64,
                                };
                                crew.share(jobs, scratch, |j, mut scratch| {
                                    unsafe { scratch.take(64).write_bytes(1, 64) };
                                    runs[j].fetch_add(1, Relaxed);
                                });
                                assert!(runs.iter().all(|r| r.load(Relaxed) == 1));
                            }
                        });
                    }
                });
            }
        });
    }

    #[test]
    fn every_job_runs_once_even_when_calls_overlap() {
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for round in 0..2_000 {
                        let jobs = round % 40;
                        let runs: Vec<AtomicUsize> = (0..jobs).map(|_| 0.into()).collect();
                        share(1 + round % 9, jobs, 64, |j, mut scratch| {
                            unsafe { scratch.take(64).write_bytes(1, 64) };
                            runs[j].fetch_add(1, Relaxed);
                        });
                        assert!(runs.iter().all(|r| r.load(Relaxed) == 1));
                    }
                });
            }
        });
    }
}
