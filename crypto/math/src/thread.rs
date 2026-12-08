//! Scoped threads that also run on WebAssembly.
//!
//! Natively this is `std::thread`'s scope, unchanged. On `wasm32` std cannot
//! spawn a thread:
//!
//! - without atomics (one thread), a spawned closure runs to completion on
//!   the caller's thread when it is spawned, and its handle returns that
//!   result;
//! - with atomics and rayon (wasm threads on Web Workers), a scope opened off
//!   the pool queues each spawn as a rayon job; joining it, or leaving the
//!   scope, runs it on the caller's thread if no worker has started it, else
//!   waits for it. A scope opened on a pool thread runs its spawns serially.
//!
//! Code that makes a spawned closure wait for its spawner (a channel the
//! spawner fills after the spawn) cannot run on the one-thread build.

#[cfg(not(target_family = "wasm"))]
pub use std::thread::{Scope, ScopedJoinHandle, scope};

#[cfg(all(
    target_family = "wasm",
    not(all(target_feature = "atomics", feature = "parallel"))
))]
pub use serial::{Scope, ScopedJoinHandle, scope};

#[cfg(all(
    target_family = "wasm",
    target_feature = "atomics",
    feature = "parallel"
))]
pub use pooled::{Scope, ScopedJoinHandle, pool_sites, scope, set_pool_filter, set_pool_spawns};

/// `std::thread::available_parallelism` natively; on wasm the rayon pool's
/// size (1 without threads).
pub fn available_parallelism() -> std::io::Result<core::num::NonZeroUsize> {
    #[cfg(not(target_family = "wasm"))]
    {
        std::thread::available_parallelism()
    }
    #[cfg(all(
        target_family = "wasm",
        target_feature = "atomics",
        feature = "parallel"
    ))]
    {
        Ok(core::num::NonZeroUsize::new(rayon::current_num_threads())
            .unwrap_or(core::num::NonZeroUsize::MIN))
    }
    #[cfg(all(
        target_family = "wasm",
        not(all(target_feature = "atomics", feature = "parallel"))
    ))]
    {
        Ok(core::num::NonZeroUsize::MIN)
    }
}

#[cfg(all(
    target_family = "wasm",
    not(all(target_feature = "atomics", feature = "parallel"))
))]
mod serial {
    use core::marker::PhantomData;

    /// A scope whose spawns run at once on the caller's thread.
    pub struct Scope<'scope, 'env: 'scope> {
        scope: PhantomData<&'scope mut &'scope ()>,
        env: PhantomData<&'env mut &'env ()>,
    }

    /// The result of a spawn, already computed.
    pub struct ScopedJoinHandle<'scope, T> {
        result: T,
        scope: PhantomData<&'scope ()>,
    }

    /// `std::thread::scope`'s signature; `f`'s spawns run when spawned.
    pub fn scope<'env, F, T>(f: F) -> T
    where
        F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> T,
    {
        let scope = Scope {
            scope: PhantomData,
            env: PhantomData,
        };
        f(&scope)
    }

    impl<'scope, 'env> Scope<'scope, 'env> {
        /// Runs `f` now; the handle returns its result.
        pub fn spawn<F, T>(&'scope self, f: F) -> ScopedJoinHandle<'scope, T>
        where
            F: FnOnce() -> T + Send + 'scope,
            T: Send + 'scope,
        {
            ScopedJoinHandle {
                result: f(),
                scope: PhantomData,
            }
        }
    }

    impl<T> ScopedJoinHandle<'_, T> {
        /// The spawn's result. A panic aborts on wasm, so this is never `Err`.
        pub fn join(self) -> std::thread::Result<T> {
            Ok(self.result)
        }

        /// Always finished: the spawn ran when it was spawned.
        pub fn is_finished(&self) -> bool {
            true
        }
    }
}

#[cfg(all(
    target_family = "wasm",
    target_feature = "atomics",
    feature = "parallel"
))]
mod pooled {
    //! A scope opened off the rayon pool (the thread that called the
    //! verifier) queues its spawns as rayon jobs and waits for them on a
    //! condition variable. A scope opened on a pool thread runs its spawns
    //! serially: a pool thread never blocks outside rayon's own waits (which
    //! keep stealing work), so no worker can hold a job another one waits
    //! for. A pool thread that steals a spawn while it already runs one
    //! (inside a rayon wait) leaves it to its joiner, so spawns never stack
    //! up on one worker's stack.
    use core::cell::Cell;
    use core::marker::PhantomData;
    use std::sync::{Arc, Condvar, Mutex};

    std::thread_local! {
        static IN_TASK: Cell<bool> = const { Cell::new(false) };
    }

    /// Whether scopes off the pool queue their spawns on it (else they run
    /// them serially, as on a pool thread).
    static POOL_SPAWNS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

    /// Diagnostics: turn the pooled spawns off (or back on).
    pub fn set_pool_spawns(on: bool) {
        POOL_SPAWNS.store(on, core::sync::atomic::Ordering::Relaxed);
    }

    /// Diagnostics: pool only the scopes opened at a location containing one
    /// of these words (`file.rs:line`); `None` pools every scope.
    static POOL_FILTER: Mutex<Option<Vec<String>>> = Mutex::new(None);
    /// Diagnostics: the pooled scopes' locations and their spawns.
    static POOL_SITES: Mutex<Vec<(String, usize)>> = Mutex::new(Vec::new());

    pub fn set_pool_filter(words: Option<Vec<String>>) {
        *POOL_FILTER.lock().unwrap() = words;
    }

    pub fn pool_sites() -> Vec<(String, usize)> {
        POOL_SITES.lock().unwrap().clone()
    }

    fn pool_here(at: &core::panic::Location<'_>) -> bool {
        let here = format!("{}:{}", at.file(), at.line());
        let on = match &*POOL_FILTER.lock().unwrap() {
            None => true,
            Some(words) => words.iter().any(|w| here.contains(w.as_str())),
        };
        if on {
            let mut sites = POOL_SITES.lock().unwrap();
            match sites.iter_mut().find(|(s, _)| *s == here) {
                Some((_, n)) => *n += 1,
                None => sites.push((here, 1)),
            }
        }
        on
    }

    enum State<'a, T> {
        Pending(Box<dyn FnOnce() -> T + Send + 'a>),
        Running,
        Done(T),
        Taken,
    }

    struct Task<'a, T> {
        state: Mutex<State<'a, T>>,
        done: Condvar,
    }

    trait Run: Send + Sync {
        /// Runs the closure if no one has started it.
        fn run_if_pending(&self);
        /// Runs it if pending, else waits until it is done; then drops an
        /// unread result (its borrows end with the scope).
        fn finish(&self);
    }

    impl<'a, T: 'a> Task<'a, T> {
        fn run_if_pending(&self) {
            let f = {
                let mut state = self.state.lock().unwrap();
                match std::mem::replace(&mut *state, State::Running) {
                    State::Pending(f) => f,
                    other => {
                        *state = other;
                        return;
                    }
                }
            };
            let out = f();
            *self.state.lock().unwrap() = State::Done(out);
            self.done.notify_all();
        }

        fn wait(&self) -> std::sync::MutexGuard<'_, State<'a, T>> {
            self.run_if_pending();
            let mut state = self.state.lock().unwrap();
            while matches!(*state, State::Running) {
                state = self.done.wait(state).unwrap();
            }
            state
        }
    }

    impl<'a, T: Send + 'a> Run for Task<'a, T> {
        fn run_if_pending(&self) {
            Task::run_if_pending(self)
        }

        fn finish(&self) {
            let mut state = self.wait();
            *state = State::Taken;
        }
    }

    /// A scope whose spawns are rayon jobs (off the pool) or run serially
    /// (on a pool thread).
    pub struct Scope<'scope, 'env: 'scope> {
        pooled: bool,
        // Erased to `'static`: every task is finished before the scope ends.
        tasks: Mutex<Vec<Arc<dyn Run>>>,
        scope: PhantomData<&'scope mut &'scope ()>,
        env: PhantomData<&'env mut &'env ()>,
    }

    enum Handle<'scope, T> {
        Ready(T),
        Task(Arc<Task<'scope, T>>),
    }

    /// A spawn's handle.
    pub struct ScopedJoinHandle<'scope, T>(Handle<'scope, T>);

    /// `std::thread::scope`'s signature. Every spawn is finished (run or
    /// waited for) before it returns.
    #[track_caller]
    pub fn scope<'env, F, T>(f: F) -> T
    where
        F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> T,
    {
        let at = core::panic::Location::caller();
        let scope = Scope {
            pooled: rayon::current_thread_index().is_none()
                && POOL_SPAWNS.load(core::sync::atomic::Ordering::Relaxed)
                && pool_here(at),
            tasks: Mutex::new(Vec::new()),
            scope: PhantomData,
            env: PhantomData,
        };
        let out = f(&scope);
        // Spawns may spawn: drain until no task is left.
        loop {
            let tasks = std::mem::take(&mut *scope.tasks.lock().unwrap());
            if tasks.is_empty() {
                break;
            }
            for task in tasks {
                task.finish();
            }
        }
        out
    }

    impl<'scope, 'env> Scope<'scope, 'env> {
        /// Queues `f` on the rayon pool, or runs it now on a pool thread.
        pub fn spawn<F, T>(&'scope self, f: F) -> ScopedJoinHandle<'scope, T>
        where
            F: FnOnce() -> T + Send + 'scope,
            T: Send + 'scope,
        {
            if !self.pooled {
                return ScopedJoinHandle(Handle::Ready(f()));
            }
            let task = Arc::new(Task {
                state: Mutex::new(State::Pending(Box::new(f))),
                done: Condvar::new(),
            });
            let run: Arc<dyn Run + 'scope> = task.clone();
            // SAFETY: the scope finishes every task before it returns
            // (`finish`: the closure has run and its result is dropped), so
            // a job that starts later finds the task `Taken` and reads no
            // borrow of `'scope`.
            let job: Arc<dyn Run + 'static> = unsafe { std::mem::transmute(run) };
            self.tasks.lock().unwrap().push(job.clone());
            rayon::spawn(move || {
                // Stolen inside another spawn's rayon wait: left to the joiner.
                if IN_TASK.get() {
                    return;
                }
                IN_TASK.set(true);
                job.run_if_pending();
                IN_TASK.set(false);
            });
            ScopedJoinHandle(Handle::Task(task))
        }
    }

    impl<'scope, T: 'scope> ScopedJoinHandle<'scope, T> {
        /// The spawn's result: run here if no worker has started it, else
        /// waited for.
        pub fn join(self) -> std::thread::Result<T> {
            match self.0 {
                Handle::Ready(out) => Ok(out),
                Handle::Task(task) => {
                    let mut state = task.wait();
                    match std::mem::replace(&mut *state, State::Taken) {
                        State::Done(out) => Ok(out),
                        _ => unreachable!("a finished task holds its result once"),
                    }
                }
            }
        }

        /// Whether the spawn has finished.
        pub fn is_finished(&self) -> bool {
            match &self.0 {
                Handle::Ready(_) => true,
                Handle::Task(task) => {
                    matches!(*task.state.lock().unwrap(), State::Done(_) | State::Taken)
                }
            }
        }
    }
}
