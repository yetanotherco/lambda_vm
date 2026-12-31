#[cfg(not(feature = "op-count"))]
#[global_allocator]
static ALLOC: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

/// EXPERIMENT: the system's allocator (which DHAT reads), its bytes counted.
#[cfg(feature = "op-count")]
#[global_allocator]
static ALLOC: counting::Counting = counting::Counting;

#[cfg(feature = "op-count")]
mod counting {
    use math::opcount::MEM;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::Ordering::Relaxed;

    pub struct Counting;

    fn took(n: usize) {
        MEM[0].fetch_add(n as u64, Relaxed);
        let live = MEM[1].fetch_add(n as u64, Relaxed) + n as u64;
        MEM[2].fetch_max(live, Relaxed);
    }

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            took(l.size());
            unsafe { System.alloc(l) }
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            took(l.size());
            unsafe { System.alloc_zeroed(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            MEM[1].fetch_sub(l.size() as u64, Relaxed);
            unsafe { System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            took(n);
            MEM[1].fetch_sub(l.size() as u64, Relaxed);
            unsafe { System.realloc(p, l, n) }
        }
    }
}

// jemalloc, never purging.
//
// This sets jemalloc's decay timers (`dirty_decay_ms`, `muzzy_decay_ms`) to
// -1, so freed pages stay resident instead of going back to the OS. The
// prover allocates and frees multi-hundred-MiB host buffers continuously, and
// handing those pages back costs minor faults on the worker threads each time.
// The price is a higher peak RSS.
//
// `_RJEM_MALLOC_CONF` in the environment still overrides this, which is how a
// measurement arm puts the default policy back. It has to be that spelling:
// `tikv-jemalloc-sys` builds with `--with-jemalloc-prefix=_rjem_` under default
// features, and jemalloc then reads one env name chosen at configure time
// (`jemalloc.c`, `obtain_malloc_conf` source 3), so plain `MALLOC_CONF` is read
// by nothing here and would set an arm to the default policy without saying it
// did not. The file source is prefixed too: `/etc/_rjem_malloc.conf`.
//
// jemalloc reads this symbol as a `const char *` before `main` is entered, so
// the value has to be in the initializer, and the name is the prefixed one
// `tikv-jemalloc-sys` declares (`#[cfg_attr(prefixed, link_name =
// "_rjem_malloc_conf")]`, its `src/lib.rs`). None of that is compiler-checked.
// `prover/tests/jemalloc_conf.rs` reads both options back out of jemalloc, but
// it carries its own copy of this block and reads its own process: it pins the
// pattern. This binary's own unit tests read this export back
// (`the_binary_runs_its_never_purge_posture`): deleting the lines below turns
// that test red.
//
// On Linux the posture also asks for transparent huge pages: `thp:always` has
// jemalloc madvise its extents `MADV_HUGEPAGE`, and `metadata_thp:always` its
// own metadata, so a box whose THP mode is `madvise` faults the prover's big
// host buffers 2 MiB at a time instead of 4 KiB. The proof bytes are the same
// either way: only where the pages come from moves. Other systems have no THP
// and keep the two decay words.
//
// The words are `prover::alloc_purge::NEVER_PURGE_CONF`, one constant with the
// prover's lib-test harness, which exports the same symbol.
#[allow(non_upper_case_globals)]
#[unsafe(export_name = "_rjem_malloc_conf")]
pub static malloc_conf: Option<&'static core::ffi::c_char> =
    Some(unsafe { &*(prover::alloc_purge::NEVER_PURGE_CONF.as_ptr() as *const core::ffi::c_char) });

/// This binary's jemalloc, as the prover asks it (`prover::alloc_purge`): its
/// statistics, and a purge of every arena's dirty pages. Installed at the top
/// of `main`, so the block's purge points (`LAMBDA_VM_ALLOC_PURGE`, `auto` by
/// default) run here as they do in the prover's own tests. It also reads back
/// the never-purge posture it runs for the `BLOCK POSTURE SET` line and its
/// test.
pub mod allocator {
    use prover::alloc_purge::{AllocStats, AllocatorHooks};

    pub const HOOKS: AllocatorHooks = AllocatorHooks { stats, purge_all };

    /// jemalloc's statistics, the epoch turned first (they are cached until
    /// it turns).
    fn stats() -> Option<AllocStats> {
        use tikv_jemalloc_ctl::{epoch, stats};
        epoch::advance().ok()?;
        Some(AllocStats {
            allocated: stats::allocated::read().ok()?,
            active: stats::active::read().ok()?,
            resident: stats::resident::read().ok()?,
            mapped: stats::mapped::read().ok()?,
            retained: stats::retained::read().ok()?,
        })
    }

    /// `arena.<MALLCTL_ARENAS_ALL>.purge` (4096, jemalloc's "every arena"
    /// index): a control that neither reads nor writes, so every pointer is
    /// null.
    fn purge_all() -> bool {
        // SAFETY: the name is NUL-terminated, and a control that takes no
        // value is called with null old and new pointers and zero lengths, as
        // jemalloc's `NEITHER_READ_NOR_WRITE` requires.
        let rc = unsafe {
            tikv_jemalloc_sys::mallctl(
                c"arena.4096.purge".as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            eprintln!("ALLOC PURGE: arena.4096.purge returned {rc}");
        }
        rc == 0
    }

    /// The running `opt.dirty_decay_ms` and `opt.muzzy_decay_ms`: `-1` is the
    /// never-purge posture this binary compiles in.
    pub fn decay_ms() -> Option<(isize, isize)> {
        // SAFETY: both names are NUL-terminated `ssize_t` options.
        unsafe {
            Some((
                tikv_jemalloc_ctl::raw::read(b"opt.dirty_decay_ms\0").ok()?,
                tikv_jemalloc_ctl::raw::read(b"opt.muzzy_decay_ms\0").ok()?,
            ))
        }
    }

    /// The running `opt.thp` and `opt.metadata_thp` (`always` is the posture
    /// this binary compiles in on Linux); `None` where jemalloc has no such
    /// option.
    pub fn thp() -> Option<(String, String)> {
        let read = |name: &[u8]| -> Option<String> {
            // SAFETY: the name is NUL-terminated and the option is a
            // `const char *` jemalloc keeps for the process's life.
            let ptr: *const std::ffi::c_char =
                unsafe { tikv_jemalloc_ctl::raw::read(name) }.ok()?;
            (!ptr.is_null()).then(|| {
                // SAFETY: a non-null option string is NUL-terminated.
                unsafe { std::ffi::CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned()
            })
        };
        Some((read(b"opt.thp\0")?, read(b"opt.metadata_thp\0")?))
    }
}

/// The block's production posture ([`prover::setup::POSTURE`]), installed as
/// the library's defaults for every knob the environment leaves unset
/// ([`prover::setup::install`]), for `verify` too. Nothing is written to the
/// environment. The base hash is not posture: it is the build's
/// (`hash_pin::BLOCK_BASE`). Returns the lines that say what it set and what
/// it left.
pub fn posture_lines() -> Vec<String> {
    let plan = prover::setup::install();
    let decay = match allocator::decay_ms() {
        Some((-1, -1)) => "never purge (dirty -1, muzzy -1)".to_string(),
        Some((d, m)) => format!("dirty_decay_ms {d}, muzzy_decay_ms {m} (_RJEM_MALLOC_CONF)"),
        None => "unread".to_string(),
    };
    let decay = match allocator::thp() {
        Some((thp, meta)) => format!("{decay} · thp {thp}, metadata_thp {meta}"),
        None => decay,
    };
    let words = |w: Vec<String>| {
        if w.is_empty() {
            "none".to_string()
        } else {
            w.join(" ")
        }
    };
    let lines = vec![format!(
        "BLOCK POSTURE SET: {} · from the environment: {} · jemalloc: {decay}",
        words(plan.set.iter().map(|(n, v)| format!("{n}={v}")).collect()),
        words(plan.env.clone()),
    )];
    lines
}
