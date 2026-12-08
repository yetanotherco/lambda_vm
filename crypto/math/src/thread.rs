//! Scoped threads that also run on WebAssembly.
//!
//! Natively this is `std::thread`'s scope, unchanged. On `wasm32` std cannot
//! spawn a thread, so a spawned closure runs to completion on the caller's
//! thread when it is spawned, and its handle returns that result. A caller
//! that spawns work and joins it later gets the same results in a serial
//! order. Code that makes a spawned closure wait for its spawner (a channel
//! the spawner fills after the spawn) cannot run here.

#[cfg(not(target_family = "wasm"))]
pub use std::thread::{Scope, ScopedJoinHandle, scope};

#[cfg(target_family = "wasm")]
pub use serial::{Scope, ScopedJoinHandle, scope};

#[cfg(target_family = "wasm")]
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
