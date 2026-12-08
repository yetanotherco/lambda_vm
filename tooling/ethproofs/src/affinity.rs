use std::process::Command;

/// Detect and log the child CPU sets once, before starting any tools.
pub fn initialize() {
    #[cfg(target_os = "linux")]
    linux::initialize();
    #[cfg(not(target_os = "linux"))]
    eprintln!("CPU affinity disabled: requires Linux");
}

pub(crate) fn side(command: &mut Command) -> &mut Command {
    #[cfg(target_os = "linux")]
    if let Some(sets) = linux::SETS.get().and_then(Option::as_ref) {
        linux::pin(command, sets.side);
        command.env("RAYON_NUM_THREADS", sets.side_threads.to_string());
    }
    command
}

pub(crate) fn prover(command: &mut Command) -> &mut Command {
    #[cfg(target_os = "linux")]
    if let Some(sets) = linux::SETS.get().and_then(Option::as_ref) {
        linux::pin(command, sets.prover);
    }
    command
}

#[cfg(target_os = "linux")]
mod linux {
    use std::collections::BTreeMap;
    use std::io;
    use std::os::unix::process::CommandExt;
    use std::path::Path;
    use std::process::Command;
    use std::sync::OnceLock;

    pub(super) struct CpuSets {
        pub(super) side: libc::cpu_set_t,
        pub(super) prover: libc::cpu_set_t,
        pub(super) side_threads: usize,
    }

    pub(super) static SETS: OnceLock<Option<CpuSets>> = OnceLock::new();

    pub(super) fn initialize() {
        SETS.get_or_init(|| {
            let split = available_cpus()
                .map_err(|e| format!("cannot read the allowed CPU mask: {e}"))
                .and_then(|allowed| split_cpus(Path::new("/sys/devices/system/cpu"), &allowed));
            match split {
                Ok((side, prover)) => {
                    eprintln!("CPU affinity: SIDE {side:?}, PROVER {prover:?}");
                    Some(CpuSets {
                        side: mask(&side),
                        prover: mask(&prover),
                        side_threads: side.len(),
                    })
                }
                Err(reason) => {
                    eprintln!("CPU affinity disabled: {reason}");
                    None
                }
            }
        });
    }

    fn available_cpus() -> io::Result<libc::cpu_set_t> {
        // SAFETY: zero is an empty CPU mask, and the syscall writes into it.
        let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        if unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut allowed) } == 0 {
            Ok(allowed)
        } else {
            Err(io::Error::last_os_error())
        }
    }

    fn split_cpus(
        root: &Path,
        allowed: &libc::cpu_set_t,
    ) -> Result<(Vec<usize>, Vec<usize>), String> {
        let mut cores = BTreeMap::<(usize, u32), Vec<usize>>::new();
        for cpu in 0..libc::CPU_SETSIZE as usize {
            // SAFETY: cpu is within the mask's capacity and allowed is initialized.
            if !unsafe { libc::CPU_ISSET(cpu, allowed) } {
                continue;
            }
            let topology = root.join(format!("cpu{cpu}/topology"));
            let read = |name| {
                let path = topology.join(name);
                std::fs::read_to_string(&path)
                    .map_err(|e| format!("cannot read {}: {e}", path.display()))
            };
            let core_id = read("core_id")?
                .trim()
                .parse()
                .map_err(|_| format!("invalid core_id for CPU {cpu}"))?;
            // Order physical cores by their first logical CPU. It also
            // distinguishes cores whose hardware IDs repeat across sockets.
            let siblings = read("thread_siblings_list")?;
            let first_sibling = siblings
                .trim()
                .split([',', '-'])
                .next()
                .and_then(|first| first.parse().ok())
                .ok_or_else(|| format!("invalid thread_siblings_list for CPU {cpu}"))?;
            cores.entry((first_sibling, core_id)).or_default().push(cpu);
        }
        if cores.len() <= 4 {
            return Err(format!("only {} physical cores available", cores.len()));
        }
        let side_start = *cores.keys().rev().nth(1).unwrap();
        let collect = |cores: BTreeMap<_, Vec<_>>| {
            let mut cpus: Vec<_> = cores.into_values().flatten().collect();
            cpus.sort_unstable();
            cpus
        };
        let side = collect(cores.split_off(&side_start));
        Ok((side, collect(cores)))
    }

    fn mask(cpus: &[usize]) -> libc::cpu_set_t {
        // SAFETY: zero is an empty CPU mask and every CPU comes from the allowed mask.
        let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for &cpu in cpus {
            unsafe { libc::CPU_SET(cpu, &mut mask) };
        }
        mask
    }

    pub(super) fn pin(command: &mut Command, mask: libc::cpu_set_t) {
        // SAFETY: the child hook only sets its affinity using a prebuilt mask
        // and reports the syscall's errno on failure.
        unsafe {
            command.pre_exec(move || {
                if libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &mask) == 0 {
                    Ok(())
                } else {
                    Err(io::Error::last_os_error())
                }
            });
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn reserves_the_last_two_cores_with_their_allowed_siblings() {
            let root = tempfile::tempdir().unwrap();
            for core in 0..6 {
                let siblings = format!("{core},{}\n", core + 6);
                for cpu in [core, core + 6] {
                    let topology = root.path().join(format!("cpu{cpu}/topology"));
                    std::fs::create_dir_all(&topology).unwrap();
                    std::fs::write(topology.join("core_id"), (core % 3).to_string()).unwrap();
                    std::fs::write(topology.join("thread_siblings_list"), &siblings).unwrap();
                }
            }
            let allowed = mask(&(0..11).collect::<Vec<_>>());
            let (side, prover) = split_cpus(root.path(), &allowed).unwrap();
            assert_eq!(side, [4, 5, 10]);
            assert_eq!(prover, [0, 1, 2, 3, 6, 7, 8, 9]);

            let four_cores = mask(&[0, 1, 2, 3, 6, 7, 8, 9]);
            assert!(split_cpus(root.path(), &four_cores).is_err());
            assert!(split_cpus(&root.path().join("missing"), &allowed).is_err());
        }
    }
}
