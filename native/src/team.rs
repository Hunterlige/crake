//! Threads that share the jobs of one call, and wait for the next call when it is done.
//!
//! Calls may overlap: each borrows idle threads, and starts new ones when too few are idle.
//! Like Accelerate and OpenMP, none of this survives a `fork` without an `exec`.

use crate::blas;
use crate::ops::{MAX_ROWS, TOGETHER};
use std::cell::Cell;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};
use std::thread::{self, Thread};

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
    let call = Call {
        job: &job,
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
    call.work();
    blas::restore_threading(before);
    // No job is left, so those that have not woken up yet need not.
    for worker in &team {
        if !worker.call.swap(std::ptr::null_mut(), AcqRel).is_null() {
            call.helpers.fetch_sub(1, AcqRel);
        }
    }
    wait_until(|| call.helpers.load(Acquire) == 0);
    IDLE.lock().unwrap().extend(team);
}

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
    if passes * rows == 0 {
        return;
    }
    // Reading a pass's keys is worth a thread even for one row.
    let teams = threads.min((passes * rows / MIN_ROWS).max(passes)).max(1);
    let mut block = (passes * rows).div_ceil(teams).min(rows).min(MAX_ROWS);
    if block > TOGETHER {
        block = block.next_multiple_of(TOGETHER);
    }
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
