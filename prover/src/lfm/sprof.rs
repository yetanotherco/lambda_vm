//! Scratch (strip lane, test only): a flat SIGPROF sampler. Records the interrupted PC while a
//! tag is set; symbolized afterwards with addr2line on the test binary.
#![allow(dead_code)]
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};

const CAP: usize = 1 << 22;
static TAG: AtomicU8 = AtomicU8::new(0);
static N: AtomicUsize = AtomicUsize::new(0);
static BUF: [AtomicU64; CAP] = [const { AtomicU64::new(0) }; CAP];

unsafe extern "C" {
    fn setitimer(which: i32, new: *const libc::itimerval, old: *mut libc::itimerval) -> i32;
}

extern "C" fn on_prof(_sig: i32, _info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    let tag = TAG.load(Ordering::Relaxed);
    if tag == 0 {
        return;
    }
    let pc = unsafe { (*(ctx as *const libc::ucontext_t)).uc_mcontext.gregs[libc::REG_RIP as usize] }
        as u64;
    let i = N.fetch_add(1, Ordering::Relaxed);
    if i < CAP {
        BUF[i].store(pc | (tag as u64) << 56, Ordering::Relaxed);
    }
}

/// Starts process-wide CPU-time sampling every `us` microseconds.
pub(crate) fn start(us: i64) {
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_prof as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGPROF, &sa, std::ptr::null_mut());
        let tv = libc::timeval {
            tv_sec: 0,
            tv_usec: us as libc::suseconds_t,
        };
        let it = libc::itimerval {
            it_interval: tv,
            it_value: tv,
        };
        setitimer(libc::ITIMER_PROF, &it, std::ptr::null_mut());
    }
}

pub(crate) fn tag(t: u8) {
    TAG.store(t, Ordering::Relaxed);
}

/// Stops sampling and writes `pc_minus_bias tag` lines to `path`.
pub(crate) fn dump(path: &str) {
    unsafe {
        let z = libc::itimerval {
            it_interval: libc::timeval { tv_sec: 0, tv_usec: 0 },
            it_value: libc::timeval { tv_sec: 0, tv_usec: 0 },
        };
        setitimer(libc::ITIMER_PROF, &z, std::ptr::null_mut());
    }
    let exe = std::fs::read_link("/proc/self/exe").unwrap();
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    let exe_s = exe.to_string_lossy().to_string();
    let mut bias = 0u64;
    for l in maps.lines() {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() >= 6 && f[5] == exe_s && f[2] == "00000000" {
            bias = u64::from_str_radix(f[0].split('-').next().unwrap(), 16).unwrap();
            break;
        }
    }
    let n = N.load(Ordering::Relaxed).min(CAP);
    let mut s = format!("# exe {exe_s} bias {bias:x} n {n}\n");
    for x in BUF.iter().take(n) {
        let v = x.load(Ordering::Relaxed);
        let pc = v & ((1u64 << 56) - 1);
        let t = (v >> 56) as u8 as char;
        s.push_str(&format!("{:x} {t}\n", pc.wrapping_sub(bias)));
    }
    std::fs::write(path, s).unwrap();
    N.store(0, Ordering::Relaxed);
}
