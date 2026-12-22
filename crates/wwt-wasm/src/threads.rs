//! Threads for a whole-PE translation in the browser (builds with atomics).
//!
//! A thread is a worker that instantiates this module on the same shared
//! memory. The host starts one like this:
//!
//! 1. The instance that will translate calls `wwt_thread_new` with the values
//!    of `__tls_size` and `__tls_align`. It returns the address of
//!    `[stack top: u32, thread-local storage: u32]`.
//! 2. The worker instantiates the module, sets `__stack_pointer` to the
//!    stack top, calls `__wasm_init_tls` with the storage's address, then
//!    `wwt_thread_run` with the stack top.
//! 3. When that traps, the worker resets `__stack_pointer` and calls
//!    `wwt_thread_failed`. The translation then traps too.
//! 4. After its last translation, the first instance calls
//!    `wwt_threads_end`, and `wwt_thread_run` returns. A browser takes
//!    seconds to end a worker that is blocked, and the shared memory lives
//!    as long.
//!
//! Threads can join while a translation runs, so it need not wait for them.
//! Before each batch of functions they ask the host's `pe_thread_limit` how
//! many threads besides the translating one may work.

use std::alloc::{alloc, handle_alloc_error, Layout};
use std::cell::Cell;
use std::sync::{Condvar, Mutex};

use wwt::parallel::Threads;

/// As much as the first thread gets from the linker. The engine's own stack,
/// which holds most of a frame, runs out first.
const STACK: usize = 1 << 20;
/// Written at the end of each stack, where an overflow would arrive.
const CANARY: u32 = 0x5741_4c4c;

#[derive(Clone, Copy)]
struct Job(*const (dyn Fn() + Sync));

// The job is `Sync`, and `WorkerThreads::run` outlives every use of it.
unsafe impl Send for Job {}

struct Pool {
    job: Option<Job>,
    /// Counts the jobs, for a thread to tell a new one from the last it did.
    jobs: u32,
    working: usize,
    threads: u32,
    failed: bool,
    ended: bool,
}

static POOL: Mutex<Pool> = Mutex::new(Pool {
    job: None,
    jobs: 0,
    working: 0,
    threads: 0,
    failed: false,
    ended: false,
});
static NEW_JOB: Condvar = Condvar::new();
static JOB_DONE: Condvar = Condvar::new();

extern "C" {
    /// In `heap.rs`.
    fn wwt_release_thread_heap();
}

#[link(wasm_import_module = "bottleship")]
unsafe extern "C" {
    safe fn pe_thread_limit() -> u32;
}

thread_local! {
    /// 0 for the translating thread, then counted from 1.
    static NUMBER: Cell<u32> = const { Cell::new(0) };
}

/// The workers that have joined, and the thread that translates.
pub struct WorkerThreads;

impl Threads for WorkerThreads {
    fn run(&self, others: &(dyn Fn() + Sync), own: &mut dyn FnMut()) {
        // SAFETY: only the lifetime changes. This function returns after
        // taking the job back and waiting for the threads that work on it.
        let job = unsafe {
            std::mem::transmute::<*const (dyn Fn() + Sync), *const (dyn Fn() + Sync + 'static)>(
                others,
            )
        };
        {
            let mut pool = POOL.lock().unwrap();
            pool.job = Some(Job(job));
            pool.jobs = pool.jobs.wrapping_add(1);
        }
        NEW_JOB.notify_all();
        own();
        let mut pool = POOL.lock().unwrap();
        pool.job = None;
        while pool.working > 0 && !pool.failed {
            pool = JOB_DONE.wait(pool).unwrap();
        }
        assert!(!pool.failed, "a translation thread failed");
    }

    fn goes_on(&self) -> bool {
        NUMBER.get() <= pe_thread_limit()
    }
}

/// Memory for one more thread: see the module's documentation.
#[no_mangle]
pub extern "C" fn wwt_thread_new(tls_size: usize, tls_align: usize) -> *const [u32; 2] {
    let new = |size: usize, align: usize| -> *mut u8 {
        let layout = Layout::from_size_align(size.max(1), align.max(16)).unwrap();
        // SAFETY: the size is not zero. The thread keeps the memory for the
        // life of the module.
        let p = unsafe { alloc(layout) };
        if p.is_null() {
            handle_alloc_error(layout);
        }
        p
    };
    let stack = new(STACK, 16);
    // SAFETY: the stack is larger and aligned.
    unsafe { stack.cast::<u32>().write(CANARY) };
    let tls = new(tls_size, tls_align);
    Box::leak(Box::new([stack as u32 + STACK as u32, tls as u32]))
}

/// Works on every job until `wwt_threads_end`, on the stack that ends at
/// `stack_top`.
#[no_mangle]
pub extern "C" fn wwt_thread_run(stack_top: *const u8) {
    let mut pool = POOL.lock().unwrap();
    pool.threads += 1;
    NUMBER.set(pool.threads);
    let mut last = pool.jobs.wrapping_sub(1);
    while !pool.ended {
        let job = match pool.job {
            Some(job) if pool.jobs != last && WorkerThreads.goes_on() => job,
            _ => {
                pool = NEW_JOB.wait(pool).unwrap();
                continue;
            }
        };
        last = pool.jobs;
        pool.working += 1;
        drop(pool);
        // SAFETY: `WorkerThreads::run` waits while `working` counts this.
        unsafe { (*job.0)() };
        // SAFETY: the stack's lowest word, written by `wwt_thread_new`.
        let end = unsafe { stack_top.sub(STACK).cast::<u32>().read_volatile() };
        assert_eq!(end, CANARY, "stack overflow");
        // The next job may be far off, and what this thread freed could not
        // serve the others until then.
        // SAFETY: it only touches this thread's own part of the heap.
        unsafe { wwt_release_thread_heap() };
        pool = POOL.lock().unwrap();
        pool.working -= 1;
        if pool.working == 0 {
            JOB_DONE.notify_one();
        }
    }
}

/// Lets the other threads go. Only after a translation that did not trap:
/// one that did may still hold the lock.
#[no_mangle]
pub extern "C" fn wwt_threads_end() {
    POOL.lock().unwrap().ended = true;
    NEW_JOB.notify_all();
}

/// Ends the translation: a thread trapped and what it held is lost.
#[no_mangle]
pub extern "C" fn wwt_thread_failed() {
    POOL.lock().unwrap().failed = true;
    JOB_DONE.notify_one();
}
