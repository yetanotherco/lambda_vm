//! The publisher in fast-forward against a local API (127.0.0.1 only) that
//! answers as slowly as the live one did: block times, send times and
//! timeouts are all divided by [`SPEED`].

use std::collections::HashMap;
use std::io::BufRead;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::AtomicBool;

use super::*;
use crate::client::Http;

/// Replayed seconds per second, unless a test names its own.
const SPEED: u32 = 100;
const HASH: [u8; 32] = [0x11; 32];

/// `seconds` of the replayed time.
fn scaled(seconds: f64, speed: u32) -> Duration {
    Duration::from_secs_f64(seconds / f64::from(speed))
}

/// A small deterministic generator (splitmix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.next()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.next()).cos()
    }
}

/// How the API treats one block, the same whatever the client does.
#[derive(Clone, Copy)]
struct Plan {
    /// When its proof is ready, in replayed seconds.
    ready: f64,
    /// Seconds to the answer of its first send; `None`: accepted, no answer.
    answer: Option<f64>,
    /// Every send of it is refused with a 503, after `answer`.
    refused: bool,
}

/// Live send times: a log-normal with its median at 6 s and p90 at 12 s. An
/// answer past the client's 20 s is none, and so is a share of the others:
/// about 2 % of all sends, and 14 % in a slow spell (6 %, and the 9 % whose
/// answer would take longer than 20 s). Slow spells (about 40 blocks, one in
/// about 600) make the live drops' bursts; their slowdown and their share of
/// lost answers are fitted to the live drop rate, not measured.
fn plans(seed: u64, blocks: usize) -> Vec<Plan> {
    const SPREAD: f64 = 0.541; // ln(12 / 6) / 1.2816
    const SLOWDOWN: f64 = 1.6;
    let mut rng = Rng(seed);
    let (mut slot, mut slow) = (0.0, false);
    (0..blocks)
        .map(|_| {
            // A missed slot now and then.
            slot += if rng.next() < 0.007 { 24.0 } else { 12.0 };
            let turn = rng.next();
            slow = if slow {
                turn >= 1.0 / 40.0
            } else {
                turn < 1.0 / 600.0
            };
            let (median, lost) = if slow {
                (6.0 * SLOWDOWN, 0.06)
            } else {
                (6.0, 0.005)
            };
            let answer = median * (SPREAD * rng.normal()).exp();
            let unanswered = rng.next() < lost || answer >= 20.0;
            Plan {
                ready: slot + 2.3 + 4.0 * rng.next(),
                answer: (!unanswered).then_some(answer),
                refused: false,
            }
        })
        .collect()
}

/// How the local API behaves.
#[derive(Clone, Copy)]
struct Service {
    /// It handles one `proved` at a time: the worst case for parallel sends.
    serial: bool,
    /// Replayed seconds per second.
    speed: u32,
}

const SIDE_BY_SIDE: Service = Service {
    serial: false,
    speed: SPEED,
};

#[derive(Default)]
struct Seen {
    first_send: HashMap<u64, Instant>,
    accepted: HashMap<u64, usize>,
    conflicts: usize,
    /// Requests of the same block open at once.
    overlaps: usize,
    open: Vec<u64>,
    most_open: usize,
}

struct Api {
    url: String,
    seen: Arc<Mutex<Seen>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Api {
    fn start(first: u64, plans: Arc<Vec<Plan>>, service: Service) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Seen::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (record, stopping) = (Arc::clone(&seen), Arc::clone(&stop));
        let thread = thread::spawn(move || {
            let turn = Arc::new(Mutex::new(()));
            let mut requests = Vec::new();
            for stream in listener.incoming() {
                if stopping.load(Ordering::SeqCst) {
                    break;
                }
                let (plans, seen) = (Arc::clone(&plans), Arc::clone(&record));
                let turn = service.serial.then(|| Arc::clone(&turn));
                requests.retain(|request: &JoinHandle<()>| !request.is_finished());
                requests.push(thread::spawn(move || {
                    answer(
                        stream.unwrap(),
                        first,
                        &plans,
                        &seen,
                        turn.as_deref(),
                        service.speed,
                    );
                }));
            }
            for request in requests {
                request.join().unwrap();
            }
        });
        Self {
            url,
            seen,
            stop,
            thread: Some(thread),
        }
    }

    fn stop(mut self) -> Seen {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.url.trim_start_matches("http://"));
        self.thread.take().unwrap().join().unwrap();
        std::mem::take(&mut self.seen.lock().unwrap())
    }
}

fn reply(stream: &mut TcpStream, status: u16, body: &str) {
    // The client may have given up.
    let _ = write!(
        stream,
        "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

fn answer(
    mut stream: TcpStream,
    first_block: u64,
    plans: &[Plan],
    seen: &Mutex<Seen>,
    turn: Option<&Mutex<()>>,
    speed: u32,
) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let (mut line, mut length) = (String::new(), 0);
    reader.read_line(&mut line).unwrap();
    let proved = line.contains("/proofs/proved");
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).unwrap();
        let header = header.trim_end().to_ascii_lowercase();
        if header.is_empty() {
            break;
        }
        if let Some(value) = header.strip_prefix("content-length:") {
            length = value.trim().parse().unwrap();
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    if !proved {
        // The canonical hash of the height asked for.
        let number = &body["params"][0];
        let hash = parse::hex(&HASH);
        let header = format!(
            r#"{{"jsonrpc":"2.0","id":1,"result":{{"number":{number},"hash":"0x{}"}}}}"#,
            hash.trim_start_matches("0x")
        );
        return reply(&mut stream, 200, &header);
    }
    let block = body["block_number"].as_u64().unwrap();
    let start = Instant::now();
    {
        let mut seen = seen.lock().unwrap();
        seen.first_send.entry(block).or_insert(start);
        if seen.open.contains(&block) {
            seen.overlaps += 1;
        }
        seen.open.push(block);
        seen.most_open = seen.most_open.max(seen.open.len());
    }
    let close = |seen: &mut Seen| {
        let at = seen.open.iter().position(|open| *open == block).unwrap();
        seen.open.swap_remove(at);
    };
    let _turn = turn.map(|turn| turn.lock().unwrap());
    let plan = plans[(block - first_block) as usize];
    let first = {
        let mut seen = seen.lock().unwrap();
        // One row a block, as in the API: a second one is a conflict.
        let first = !seen.accepted.contains_key(&block);
        if first && !plan.refused {
            seen.accepted.insert(block, 1);
        } else if !first {
            seen.conflicts += 1;
        }
        first
    };
    let (wait, status) = match (first, plan.answer) {
        (_, Some(answer)) if plan.refused => (scaled(answer, speed), Some(503)),
        (true, Some(answer)) => (scaled(answer, speed), Some(200)),
        // Until the client's timeout.
        (true, None) => (scaled(20.0, speed), None),
        (false, _) => (scaled(1.0, speed), Some(409)),
    };
    // Open until the answer, or until the client gives up and disconnects;
    // the API's own work goes on either way.
    let end = Instant::now() + wait;
    // A read's timeout can end an eighth late on Linux; the sleep after it
    // is exact.
    let listen = if status.is_some() {
        wait * 4 / 5
    } else {
        wait * 2
    };
    stream
        .set_read_timeout(Some(listen.max(Duration::from_millis(1))))
        .unwrap();
    let gone = matches!(reader.read(&mut [0]), Ok(0));
    if gone {
        close(&mut seen.lock().unwrap());
    }
    thread::sleep(end.saturating_duration_since(Instant::now()));
    if !gone {
        close(&mut seen.lock().unwrap());
    }
    if let Some(status) = status {
        reply(&mut stream, status, r#"{"proof_id": 1}"#);
    }
}

#[derive(Debug, Default)]
struct Outcome {
    blocks: usize,
    dropped: Vec<u64>,
    unanswered: usize,
    longest_wait: f64,
    most_open: usize,
    conflicts: usize,
    overlaps: usize,
}

/// Feeds the proofs of `plans`, for the blocks from `first` on, to `senders`
/// publishers at their replayed times.
fn replay(first: u64, plans: Vec<Plan>, senders: usize, service: Service) -> Outcome {
    let blocks = plans.len();
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    let cli = tests::script(
        dir,
        "cli",
        "[ \"$1\" != verifier-key ] || printf key > \"$4\"",
    );
    let elf = dir.join("elf");
    fs::write(&elf, "elf").unwrap();
    // Version 5, profile 2, no tables, then a 192-byte GP2 public output.
    let mut proof = b"LVBLOCK3\x05\x02".to_vec();
    proof.extend([0; 25]);
    proof.extend([0xc0, 0x01]);
    proof.extend([0; 64]);
    proof.extend(HASH);
    proof.extend([0; 96]);
    let tools = Tools {
        cli,
        converter: PathBuf::new(),
        replay: None,
    };
    let verifier = Verifier::build(&tools, &elf, dir, 2).unwrap();
    let plans = Arc::new(plans);
    let api = Api::start(first, Arc::clone(&plans), service);
    let http = Http::new(&api.url, "made-up-key".into())
        .unwrap()
        .sped_up(service.speed)
        .until_the_budget();
    let sinks = (0..senders)
        .map(|_| Box::new(http.clone()) as Box<dyn Sink + Send>)
        .collect();
    let finished = Mailbox::<Published>::new(PUBLISH_SLOTS);
    let health = Arc::new(Mutex::new(Health::default()));
    let workers = start_publishers(Arc::clone(&finished), tools, verifier, sinks, health);
    let retention = Arc::new(Mutex::new(Retention::default()));
    let start = Instant::now();
    let mut ready = HashMap::new();
    let mut dropped = Vec::new();
    for (plan, n) in plans.iter().zip(first..) {
        let work_dir = dir.join(format!("block-{n}"));
        fs::create_dir(&work_dir).unwrap();
        let path = work_dir.join("proof");
        fs::write(&path, &proof).unwrap();
        let mut timeline = Timeline::new(n, None, SystemTime::now());
        timeline.artifacts = Some(BlockArtifacts {
            sequence: n,
            dir: work_dir.clone(),
            retention: Arc::clone(&retention),
        });
        let published = Published {
            job: BlockJob {
                block_number: n,
                head_hash: Some(HASH),
                cluster_id: 9,
                elf: elf.clone(),
                witness: Witness::Rpc {
                    url: api.url.clone(),
                    fallback: None,
                    network: "mainnet".into(),
                },
                work_dir,
                compression: 2,
                prove_timeout: Duration::from_secs(1),
            },
            proven: Proven {
                prepared: Prepared {
                    block_hash: HASH,
                    input: PathBuf::new(),
                    fetch_ms: 0,
                    convert_ms: 0,
                },
                proof: Proof {
                    path,
                    proving_time_ms: 1234,
                    cycles: 1,
                    wall_ms: 1234,
                    pool_lock_ms: None,
                },
                statuses: Statuses::default(),
                timeline,
            },
        };
        thread::sleep(
            (start + scaled(plan.ready, service.speed)).saturating_duration_since(Instant::now()),
        );
        ready.insert(n, Instant::now());
        match finished.put(published) {
            Ok(Some(oldest)) => dropped.push(oldest.job.block_number),
            Ok(None) => {}
            Err(_) => panic!("the publishers stopped"),
        }
    }
    finished.close();
    for worker in workers {
        worker.join().unwrap();
    }
    let seen = api.stop();
    for n in (first..).take(blocks) {
        // The API took every block that it did not refuse, or its drop was
        // reported.
        let refused = plans[(n - first) as usize].refused;
        assert!(
            seen.accepted.contains_key(&n) ^ dropped.contains(&n) ^ refused,
            "block {n}"
        );
    }
    Outcome {
        blocks,
        unanswered: seen
            .first_send
            .keys()
            .filter(|n| plans[(**n - first) as usize].answer.is_none())
            .count(),
        longest_wait: seen
            .first_send
            .iter()
            .map(|(n, sent)| (*sent - ready[n]).as_secs_f64() * f64::from(service.speed))
            .fold(0.0, f64::max),
        most_open: seen.most_open,
        conflicts: seen.conflicts,
        overlaps: seen.overlaps,
        dropped,
    }
}

/// `shards` independent stretches of `blocks` blocks, side by side, the
/// first one from block `first` and each 100,000 further.
fn replay_shards(first: u64, shards: u64, blocks: usize, senders: usize, serial: bool) -> Outcome {
    let service = Service {
        serial,
        ..SIDE_BY_SIDE
    };
    let runs: Vec<_> = (0..shards)
        .map(|shard| {
            let first = first + shard * 100_000;
            thread::spawn(move || replay(first, plans(shard + 1, blocks), senders, service))
        })
        .collect();
    let mut total = Outcome::default();
    for run in runs {
        let run = run.join().unwrap();
        total.blocks += run.blocks;
        total.dropped.extend(run.dropped);
        total.unanswered += run.unanswered;
        total.longest_wait = total.longest_wait.max(run.longest_wait);
        total.most_open = total.most_open.max(run.most_open);
        total.conflicts += run.conflicts;
        total.overlaps += run.overlaps;
    }
    total
}

/// A run of unanswered sends, each retried into a 409: one publisher falls
/// behind and drops proved blocks, the client's number of them drops none.
/// No block has two requests open at once, and every block has one row.
#[test]
fn unanswered_sends_in_a_row_drop_no_block() {
    let plans: Vec<_> = (0..24)
        .map(|slot| Plan {
            ready: 12.0 * f64::from(slot),
            answer: None,
            refused: false,
        })
        .collect();
    let one = replay(1_000_000, plans.clone(), 1, SIDE_BY_SIDE);
    assert!(!one.dropped.is_empty(), "{one:?}");
    let client = replay(2_000_000, plans, PUBLISHERS, SIDE_BY_SIDE);
    assert!(client.dropped.is_empty(), "{client:?}");
    assert_eq!(client.unanswered, client.blocks, "{client:?}");
    assert_eq!(client.conflicts, client.blocks, "{client:?}");
    assert_eq!(client.overlaps, 0, "{client:?}");
    assert!(client.most_open <= PUBLISHERS, "{client:?}");
}

/// The first four proofs are always refused, after 15 s, and one is ready
/// every 12 s. The third refusal of a proof comes at 93 s at the second turn
/// of the first publisher: it must take the fifth proof then, and not after
/// another wait, which would end after the ninth one pushed it out at 96 s.
/// Slower than the other replays, for those 3 s.
#[test]
fn refused_proofs_do_not_push_out_a_good_one() {
    let plans = (0..9)
        .map(|n| Plan {
            ready: 12.0 * f64::from(n),
            answer: Some(if n < 4 { 15.0 } else { 6.0 }),
            refused: n < 4,
        })
        .collect();
    let service = Service {
        speed: 20,
        ..SIDE_BY_SIDE
    };
    let client = replay(3_000_000, plans, 2, service);
    assert!(client.dropped.is_empty(), "{client:?}");
}

/// Invariant 7: the end of a publication does not panic on a poisoned lock,
/// and frees its height.
#[test]
fn a_publication_ends_with_a_poisoned_lock() {
    let outbox = Outbox::new(Mailbox::new(PUBLISH_SLOTS), 1);
    outbox.heights().insert(7);
    thread::scope(|scope| {
        let poison = scope.spawn(|| {
            let _guard = outbox.heights.lock().unwrap();
            panic!("poison the lock");
        });
        assert!(poison.join().is_err());
    });
    assert!(outbox.heights.is_poisoned());
    drop(Height(&outbox, 7));
    assert!(outbox.heights().is_empty());
}

/// 14,400 blocks, as many as two live days, through one to three publishers,
/// against an API that answers sends side by side and one that handles them
/// one at a time. The arms run together, in about four minutes; the blocks of
/// each have their own millions, for the `ETHPROOFS SEND` lines:
/// `cargo test --lib live_send_times -- --ignored --nocapture`.
#[test]
#[ignore = "minutes of replay"]
fn a_replay_of_the_live_send_times() {
    thread::scope(|scope| {
        for (serial, senders) in [false, true]
            .into_iter()
            .flat_map(|serial| (1..=3).map(move |senders| (serial, senders)))
        {
            let first = (senders as u64 + if serial { 10 } else { 0 }) * 1_000_000;
            scope.spawn(move || {
                let total = replay_shards(first, 8, 1800, senders, serial);
                println!(
                    "REPLAY senders={senders} serial_api={serial} drops={} {total:?}",
                    total.dropped.len()
                );
            });
        }
    });
}
