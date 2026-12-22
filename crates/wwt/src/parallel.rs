//! Work shared between threads.
//!
//! What a thread is depends on the host: natively one of the operating
//! system's, in a browser a worker that the page started and lent to the
//! translator. A host provides [`Threads`]; the translator uses the loops
//! below. Their results never depend on which thread did what, so every
//! thread count produces the same module.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Threads that can work on something together.
pub trait Threads: Sync {
    /// Calls `own` on the calling thread and `others` on each other thread
    /// that is free to help, which may be none. Returns when all these calls
    /// have returned.
    fn run(&self, others: &(dyn Fn() + Sync), own: &mut dyn FnMut());

    /// Whether the thread asking, one of the others, may take more work.
    fn goes_on(&self) -> bool {
        true
    }
}

/// Only the calling thread.
pub struct OneThread;

impl Threads for OneThread {
    fn run(&self, _others: &(dyn Fn() + Sync), own: &mut dyn FnMut()) {
        own();
    }
}

/// This many threads of the operating system, the calling one included.
#[cfg(not(target_family = "wasm"))]
pub struct NativeThreads(pub usize);

#[cfg(not(target_family = "wasm"))]
impl Threads for NativeThreads {
    fn run(&self, others: &(dyn Fn() + Sync), own: &mut dyn FnMut()) {
        std::thread::scope(|s| {
            for _ in 1..self.0 {
                std::thread::Builder::new()
                    .stack_size(64 << 20)
                    .spawn_scoped(s, others)
                    .expect("cannot start a thread");
            }
            own();
        });
    }
}

/// Items a thread takes at a time. Neighbours were made one after the other
/// and share memory, which is free for new use only once all that share it
/// are done: long runs of them keep the peak low. Towards the end the runs
/// get short, so that no thread is left with much to do when the others run
/// out of work.
const FEWEST: usize = 8;
const MOST: usize = 128;

fn runs<T>(mut items: &mut [T]) -> Vec<Mutex<(usize, &mut [T])>> {
    let mut runs = vec![];
    let mut first = 0;
    while !items.is_empty() {
        let n = (items.len() / 64).clamp(FEWEST, MOST).min(items.len());
        let (run, rest) = items.split_at_mut(n);
        runs.push(Mutex::new((first, run)));
        first += n;
        items = rest;
    }
    runs
}

/// Calls `work` on every item with its index. `progress` runs on the calling
/// thread, now and then, with the number of items done.
pub fn for_each<T: Send>(
    threads: &dyn Threads,
    items: &mut [T],
    work: impl Fn(usize, &mut T) + Sync,
    progress: impl FnMut(usize),
) {
    for_each_with(threads, items, || (), |_, i, item| work(i, item), progress)
}

/// `for_each` with working memory: `scratch` makes it once per thread, and
/// `work` must not let what an earlier item left there show in its result.
pub fn for_each_with<T: Send, S>(
    threads: &dyn Threads,
    items: &mut [T],
    scratch: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, usize, &mut T) + Sync,
    mut progress: impl FnMut(usize),
) {
    let total = items.len();
    let runs = runs(items);
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let step = |scratch: &mut S| {
        let at = next.fetch_add(1, Ordering::Relaxed);
        let Some(run) = runs.get(at) else {
            return false;
        };
        // No other thread asks for this run: the lock only proves it.
        let (first, run) = &mut *run.lock().unwrap();
        for (i, item) in run.iter_mut().enumerate() {
            work(scratch, *first + i, item);
        }
        done.fetch_add(run.len(), Ordering::Relaxed);
        true
    };
    let others = || {
        let mut scratch = scratch();
        while threads.goes_on() && step(&mut scratch) {}
    };
    threads.run(&others, &mut || {
        let mut scratch = scratch();
        while step(&mut scratch) {
            progress(done.load(Ordering::Relaxed));
        }
    });
    progress(total);
}

/// The results of `work` on every item, in the items' order.
pub fn map<T: Sync, R: Send>(
    threads: &dyn Threads,
    items: &[T],
    work: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let mut results: Vec<Option<R>> = items.iter().map(|_| None).collect();
    for_each(
        threads,
        &mut results,
        |i, r| *r = Some(work(&items[i])),
        |_| {},
    );
    results.into_iter().map(Option::unwrap).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visits_every_item_once_on_any_number_of_threads() {
        for threads in [1, 2, 3, 7, 16] {
            for n in [0, 1, FEWEST - 1, FEWEST, 1000, 100 * MOST] {
                let threads = NativeThreads(threads);
                let mut items = vec![0; n];
                let mut reports = vec![];
                for_each(
                    &threads,
                    &mut items,
                    |i, item| *item += i + 1,
                    |done| reports.push(done),
                );
                assert!(items.iter().enumerate().all(|(i, &item)| item == i + 1));
                assert!(reports.is_sorted());
                assert_eq!(reports.last(), Some(&n));
                let squares = map(&threads, &items, |i| i * i);
                assert!(squares.iter().zip(&items).all(|(s, i)| *s == i * i));
            }
        }
    }

    #[test]
    #[should_panic]
    fn a_panic_on_any_thread_reaches_the_caller() {
        let mut items = vec![(); 100];
        for_each(
            &NativeThreads(4),
            &mut items,
            |i, _| assert_ne!(i, 60),
            |_| {},
        );
    }
}
