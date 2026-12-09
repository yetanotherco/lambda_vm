//! Compare the architectural state or the ordered lean records at each cut.
//! With `time`, `time-lean`, or `control-lean`, measure execution through halt.
//! aot_time <ELF> <input|-> <check|time|check-lean|time-lean|control-lean> [cycle cap]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() {
    use executor::elf::Elf;
    use executor::vm::{execution::Executor, fast::FastExecutor, memory::GuestMemory};
    use std::time::Instant;
    let args: Vec<_> = std::env::args().collect();
    if !(4..=5).contains(&args.len())
        || !matches!(
            args[3].as_str(),
            "check" | "time" | "check-lean" | "time-lean" | "control-lean"
        )
    {
        eprintln!(
            "usage: aot_time <ELF> <input|-> <check|time|check-lean|time-lean|control-lean> [cycle cap]"
        );
        std::process::exit(2);
    }
    let elf = Elf::load(&std::fs::read(&args[1]).unwrap()).unwrap();
    let input = if args[2] == "-" {
        Vec::new()
    } else {
        std::fs::read(&args[2]).unwrap()
    };
    let check = args[3] == "check";
    let max = args.get(4).map_or(u64::MAX, |s| s.parse().unwrap());
    if matches!(
        args[3].as_str(),
        "check-lean" | "time-lean" | "control-lean"
    ) {
        lean(&elf, &input, &args, max);
        return;
    }
    let start = Instant::now();
    let made = FastExecutor::new_translated_plain(&elf, input.clone());
    let mut reference = check.then(|| Executor::new(&elf, input));
    if let Some(Err(e)) = &reference {
        assert_eq!(format!("{e:?}"), format!("{:?}", made.err().unwrap()));
        println!("AOT checked setup error {:?}", args[1]);
        return;
    }
    let mut vm = made.unwrap();
    let setup = start.elapsed();
    let mut reference = reference.take().map(Result::unwrap);
    let window = 1 << 20;
    let start = Instant::now();
    let mut cuts = 0;
    let mut reference_cycles = 0;
    let cpu_start = thread_seconds();
    let check_state = |r: &Executor, v: &mut FastExecutor| {
        assert_eq!(r.pc(), v.pc(), "PC at {}", v.cycles());
        for i in 0..32 {
            assert_eq!(
                r.registers().read(i).unwrap(),
                v.registers().read(i).unwrap(),
                "x{i} at {}",
                v.cycles()
            );
        }
        assert_eq!(r.memory().public_output(), v.memory().public_output_bytes());
        assert!(
            r.memory().snapshot().same_bytes(&v.snapshot()),
            "memory at {}",
            v.cycles()
        );
    };
    if let Some(r) = &reference {
        check_state(r, &mut vm);
    }
    while vm.pc() != 0 && vm.cycles() < max {
        // Include unaligned cuts early and every production window boundary.
        let next = if check && cuts < 4 {
            [1, 3, 17, 71][cuts]
        } else {
            (vm.cycles() / window + 1) * window
        };
        let limit = (next.min(max) - vm.cycles()) as usize;
        let ran = vm.advance_state(limit);
        if let Some(r) = &mut reference {
            let want = r
                .resume_with_limit(limit)
                .map(|logs| logs.map_or(0, |l| l.len()));
            assert_eq!(
                want.as_ref().map_err(|e| format!("{e:?}")),
                ran.as_ref().map_err(|e| format!("{e:?}"))
            );
            check_state(r, &mut vm);
            if let Ok(n) = want {
                reference_cycles += n as u64;
                assert_eq!(vm.cycles(), reference_cycles);
            } else {
                break;
            }
        } else {
            ran.unwrap();
        }
        cuts += 1;
    }
    let cpu = thread_seconds() - cpu_start;
    let run = start.elapsed();
    println!(
        "AOT {} {} {} cycles={} cuts={} pc={:#x} setup={:.6} run={:.6} ns={:.3} cpu_ns={:.3} code={} output={}",
        args[3],
        args[1],
        args[2],
        vm.cycles(),
        cuts,
        vm.pc(),
        setup.as_secs_f64(),
        run.as_secs_f64(),
        run.as_nanos() as f64 / vm.cycles().max(1) as f64,
        cpu * 1e9 / vm.cycles().max(1) as f64,
        vm.translated_code_bytes(),
        vm.memory().public_output_bytes().len()
    );
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("aot_time requires Linux x86-64");
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn lean(elf: &executor::elf::Elf, input: &[u8], args: &[String], max: u64) {
    use executor::vm::fast::FastExecutor;
    use std::time::Instant;
    let mode = &args[3];
    let check = mode == "check-lean";
    let start = Instant::now();
    let mut native = (mode != "control-lean").then(|| {
        let mut vm = FastExecutor::with_translation(elf, input.to_vec())?;
        vm.enable_word_history()?;
        vm.enable_lean_stream()?;
        Ok::<_, executor::vm::execution::ExecutorError>(vm)
    });
    let mut control = (check || mode == "control-lean").then(|| {
        let mut vm = FastExecutor::new(elf, input.to_vec())?;
        vm.enable_word_history()?;
        vm.enable_lean_stream()?;
        Ok::<_, executor::vm::execution::ExecutorError>(vm)
    });
    if check && control.as_ref().unwrap().is_err() {
        assert_eq!(
            format!("{:?}", native.take().unwrap().err().unwrap()),
            format!("{:?}", control.take().unwrap().err().unwrap())
        );
        println!("AOT checked lean setup error {}", args[1]);
        return;
    }
    let mut native = native.map(Result::unwrap);
    let mut control = control.map(Result::unwrap);
    let setup = start.elapsed();
    let start = Instant::now();
    let cpu_start = thread_seconds();
    let mut cycles = 0;
    let mut cuts = 0;
    let mut accesses = 0;
    while cycles < max {
        let next = if check && cuts < 4 {
            [1, 3, 17, 71][cuts]
        } else {
            (cycles / (1 << 20) + 1) * (1 << 20)
        };
        let limit = (next.min(max) - cycles) as usize;
        let a = native.as_mut().map(|v| v.resume_word_lean(limit));
        let b = control.as_mut().map(|v| v.resume_word_lean(limit));
        if check {
            let (a, b) = (a.as_ref().unwrap(), b.as_ref().unwrap());
            assert_eq!(
                a.as_ref().err().map(|e| format!("{e:?}")),
                b.as_ref().err().map(|e| format!("{e:?}"))
            );
            if a.is_err() {
                break;
            }
            assert!(
                a.as_ref().unwrap() == b.as_ref().unwrap(),
                "lean window differs at cut {cuts}, cycle {cycles}"
            );
            let (n, r) = (native.as_mut().unwrap(), control.as_mut().unwrap());
            assert_eq!(n.pc(), r.pc());
            assert_eq!(
                n.memory().public_output_bytes(),
                r.memory().public_output_bytes()
            );
            assert!(n.snapshot().same_bytes(&r.snapshot()));
        }
        let Some((n, w)) = a.or(b).unwrap().unwrap() else {
            break;
        };
        cycles += n as u64;
        accesses += w.word_accesses.len();
        std::hint::black_box(w);
        cuts += 1;
    }
    let cpu = thread_seconds() - cpu_start;
    let run = start.elapsed();
    if check {
        let n = native.as_mut().unwrap().take_word_history_final().unwrap();
        let r = control.as_mut().unwrap().take_word_history_final().unwrap();
        assert_eq!(n.registers, r.registers);
        assert!(n.memory.same_bytes(&r.memory));
        assert!(n.shadow.pages() == r.shadow.pages(), "final word shadow");
    }
    println!(
        "AOT {mode} {} {} cycles={cycles} cuts={cuts} accesses={accesses} setup={:.6} run={:.6} ns={:.3} cpu_ns={:.3}",
        args[1],
        args[2],
        setup.as_secs_f64(),
        run.as_secs_f64(),
        run.as_nanos() as f64 / cycles.max(1) as f64,
        cpu * 1e9 / cycles.max(1) as f64
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn thread_seconds() -> f64 {
    let mut clock = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime writes one timespec into live stack storage.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut clock) };
    assert_eq!(rc, 0);
    clock.tv_sec as f64 + clock.tv_nsec as f64 * 1e-9
}
