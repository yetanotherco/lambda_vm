use super::stages::Clock;
use std::{
    fmt::Display,
    fs::File,
    io::{self, Read, Write},
    net::{Shutdown, TcpStream},
    sync::Mutex,
    time::{Duration, Instant},
};

use crate::lfm::release_files::ReleaseFiles;
use crypto::hash::blake3::chain::Blake3Std;
use digest::Digest;
use rkyv::{
    Archive, Deserialize, Serialize,
    api::high::{HighSerializer, HighValidator},
    bytecheck::CheckBytes,
    de::Pool,
    rancor::{Error as ArchiveError, Strategy},
    ser::allocator::ArenaHandle,
    util::AlignedVec,
};

pub(super) const MAX_WORKERS: usize = 8;
pub(super) const INPUT_CHUNK: usize = 1 << 20;
const HEADER: usize = 24;
pub(super) const FRAME_OVERHEAD: usize = HEADER + 8 + 32;
/// The frame layout's own version: the low byte of every header's version word.
const FORMAT: u16 = 14;
/// The proof suite this build proves (the high byte of the version word): its
/// WHIR hash and digest width, its extension degree and its security posture,
/// one bit per Cargo feature that changes them. Zero for the default suite, so
/// the default's version word is [`FORMAT`] alone.
pub(super) const SUITE: u8 = cfg!(feature = "blake2b-256") as u8
    | (cfg!(feature = "blake2b-320") as u8) << 1
    | (cfg!(feature = "ext4") as u8) << 2
    | (cfg!(feature = "security-160") as u8) << 3;
/// Frame version binds the layout, receipt ordering and count fields, and the
/// proof suite whose digests and field elements the payloads carry. Reject a
/// mismatched version before reading payloads, including on the initial
/// handshake. Authentication includes the version so peers cannot negotiate
/// different interpretations.
const VERSION: u16 = FORMAT | (SUITE as u16) << 8;

/// A suite's features by name.
fn suite_name(suite: u8) -> String {
    let names: Vec<&str> = [
        (1, "blake2b-256"),
        (2, "blake2b-320"),
        (4, "ext4"),
        (8, "security-160"),
    ]
    .into_iter()
    .filter(|(bit, _)| suite & bit != 0)
    .map(|(_, name)| name)
    .collect();
    if suite & 0xf0 != 0 {
        format!("unknown suite {suite:#04x}")
    } else if names.is_empty() {
        "default".to_owned()
    } else {
        names.join(",")
    }
}

/// The refusal of a header's version word, by name when only the proof suite
/// differs.
fn version_refusal(version: u16) -> io::Error {
    if version & 0xff == FORMAT && version >> 8 != u16::from(SUITE) {
        invalid(format!(
            "peer proves the {} suite; this build proves the {} suite",
            suite_name((version >> 8) as u8),
            suite_name(SUITE)
        ))
    } else {
        invalid(format!(
            "unsupported frame version {version}; this build speaks {VERSION}"
        ))
    }
}
pub(super) type Attempt = [u8; 16];
pub(super) type Digest32 = [u8; 32];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub(super) enum Kind {
    Challenge = 1,
    Authenticate,
    Welcome,
    Start,
    InputChunk,
    Assign,
    Witness,
    Committed,
    CommittedAll,
    Bind,
    Result,
    OpenedAll,
    Finish,
    Error,
    RangeReady,
    RangeCounts,
    StreamClosed,
    IndexBase,
    Leaf,
    LeafArtifacts,
    CompactRangeCounts,
    LeafPiece,
    InputRequest,
    InputsReady,
    BeginCommit,
    /// Start a job on a session that has already authenticated its fixed ELF.
    Job,
    /// Route 2 pair stage 2: a piece of the coordinator's level-1 arena (its
    /// base groups' words), for the worker's fill of the whole level 1.
    L1Piece,
    /// Route 2 pair stage 2: one side's level-1 receipts (roots and
    /// commit-time answers of its groups).
    L1Receipts,
    /// Route 2 pair stage 2: the worker's opened level-1 groups and their
    /// claims, under the front's seal.
    L1Parts,
    /// Route 2 pair stage 2: the worker's level-1 claims, sent once its
    /// groups are argued, before its openings end, under the front's seal.
    L1Claims,
    /// Route 2 pair stage 2: the worker's level 1 is filled and its build
    /// committed (or will not be): sent once an attempt.
    L1Ready,
    /// Route 2 pair stage 2: the coordinator's decision to split level 1 or
    /// not: sent once an attempt.
    L1Go,
    /// The end of the handshake: the release files a side loaded, by digest
    /// ([`ReleaseFiles`]). The first frame each way on an authenticated connection.
    Release,
}

impl Kind {
    fn parse(value: u16) -> io::Result<Self> {
        use Kind::*;
        [
            Challenge,
            Authenticate,
            Welcome,
            Start,
            InputChunk,
            Assign,
            Witness,
            Committed,
            CommittedAll,
            Bind,
            Result,
            OpenedAll,
            Finish,
            Error,
            RangeReady,
            RangeCounts,
            StreamClosed,
            IndexBase,
            Leaf,
            LeafArtifacts,
            CompactRangeCounts,
            LeafPiece,
            InputRequest,
            InputsReady,
            BeginCommit,
            Job,
            L1Piece,
            L1Receipts,
            L1Parts,
            L1Claims,
            L1Ready,
            L1Go,
            Release,
        ]
        .into_iter()
        .find(|&kind| kind as u16 == value)
        .ok_or_else(|| invalid("unknown frame kind"))
    }

    pub(super) fn limit(self) -> usize {
        match self {
            Self::Challenge | Self::Authenticate | Self::Welcome => 64,
            Self::Start | Self::Job => 16 << 10,
            Self::InputRequest => 8,
            Self::InputChunk => INPUT_CHUNK,
            Self::Error => 4096,
            Self::Witness => 32,
            Self::Committed => 256 << 10,
            Self::Assign | Self::Bind | Self::RangeReady | Self::LeafArtifacts => 8 << 20,
            Self::RangeCounts | Self::CompactRangeCounts => 96 << 20,
            Self::StreamClosed | Self::IndexBase => 8,
            Self::Result | Self::LeafPiece | Self::L1Piece => 16 << 20,
            Self::L1Receipts | Self::L1Claims => 8 << 20,
            Self::L1Ready | Self::L1Go => 64,
            Self::Release => ReleaseFiles::BYTES,
            Self::L1Parts => 128 << 20,
            Self::Leaf => 64 << 20,
            Self::CommittedAll
            | Self::OpenedAll
            | Self::Finish
            | Self::InputsReady
            | Self::BeginCommit => 0,
        }
    }
}

pub(super) fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

pub(super) fn remaining(deadline: Instant) -> io::Result<std::time::Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|left| !left.is_zero())
        .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "phase deadline expired"))
}

pub(super) fn random<const N: usize>() -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn header(kind: Kind, attempt: Attempt, len: usize) -> io::Result<[u8; HEADER]> {
    if len > kind.limit() || (len == 0) != (kind.limit() == 0) {
        return Err(invalid(format!("{kind:?} frame length {len} is invalid")));
    }
    let mut bytes = [0; HEADER];
    bytes[..2].copy_from_slice(&VERSION.to_be_bytes());
    bytes[2..4].copy_from_slice(&(kind as u16).to_be_bytes());
    bytes[4..20].copy_from_slice(&attempt);
    bytes[20..].copy_from_slice(&(len as u32).to_be_bytes());
    Ok(bytes)
}

fn write_parts(stream: &TcpStream, deadline: Instant, parts: &[&[u8]]) -> io::Result<()> {
    for &part in parts {
        let mut bytes = part;
        while !bytes.is_empty() {
            stream.set_write_timeout(Some(remaining(deadline)?))?;
            match (&*stream).write(bytes) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => bytes = &bytes[n..],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(())
}

fn write_handshake(
    stream: &TcpStream,
    deadline: Instant,
    kind: Kind,
    payload: &[u8],
) -> io::Result<()> {
    write_parts(
        stream,
        deadline,
        &[&header(kind, [0; 16], payload.len())?, payload],
    )
}

fn read_exact(stream: &TcpStream, deadline: Instant, mut bytes: &mut [u8]) -> io::Result<()> {
    while !bytes.is_empty() {
        stream.set_read_timeout(Some(remaining(deadline)?))?;
        match (&*stream).read(bytes) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => bytes = &mut bytes[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

struct FrameAuth {
    key: Digest32,
    direction: u8,
    sequence: u64,
}

impl FrameAuth {
    fn mac(&self, head: &[u8; HEADER], sequence: [u8; 8]) -> Hmac {
        let mut mac = Hmac::new(&self.key);
        mac.inner.update(b"lambda-vm cluster TCP frame");
        mac.inner.update([self.direction]);
        mac.inner.update(sequence);
        mac.inner.update(head);
        mac
    }

    fn advance(&mut self) -> io::Result<()> {
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| invalid("frame sequence exhausted"))?;
        Ok(())
    }
}

pub(super) struct Reader<'a> {
    stream: &'a TcpStream,
    auth: Option<&'a Mutex<FrameAuth>>,
    stale: usize,
}

impl Reader<'_> {
    pub fn receive(
        &mut self,
        deadline: Instant,
        expected: Option<Attempt>,
        kinds: &[Kind],
    ) -> io::Result<(Attempt, Kind, AlignedVec)> {
        self.receive_with_timing(deadline, expected, kinds, None)
    }

    pub fn receive_with_timing(
        &mut self,
        deadline: Instant,
        expected: Option<Attempt>,
        kinds: &[Kind],
        socket_time: Option<&mut Duration>,
    ) -> io::Result<(Attempt, Kind, AlignedVec)> {
        self.receive_frame(deadline, expected, kinds, socket_time, None)
    }

    /// An idle session waits indefinitely for the first byte. A partial frame
    /// must finish within the startup deadline.
    pub fn wait_for_job(&mut self, startup: Duration) -> io::Result<(Attempt, AlignedVec)> {
        self.stream.set_read_timeout(None)?;
        let mut first = [0];
        (&*self.stream).read_exact(&mut first)?;
        let deadline = Instant::now() + startup;
        let (attempt, _, bytes) =
            self.receive_frame(deadline, None, &[Kind::Job], None, Some(first[0]))?;
        Ok((attempt, bytes))
    }

    fn receive_frame(
        &mut self,
        deadline: Instant,
        expected: Option<Attempt>,
        kinds: &[Kind],
        mut socket_time: Option<&mut Duration>,
        mut first: Option<u8>,
    ) -> io::Result<(Attempt, Kind, AlignedVec)> {
        let stream = self.stream;
        let mut read = |bytes: &mut [u8]| {
            if let Some(time) = socket_time.as_deref_mut() {
                let start = Instant::now();
                let result = read_exact(stream, deadline, bytes);
                *time += start.elapsed();
                result
            } else {
                read_exact(stream, deadline, bytes)
            }
        };
        let mut auth = self.auth.map(|state| state.lock().unwrap());
        loop {
            let mut head = [0; HEADER];
            if let Some(first) = first.take() {
                head[0] = first;
                read(&mut head[1..])?;
            } else {
                read(&mut head)?;
            }
            let version = u16::from_be_bytes(head[..2].try_into().unwrap());
            if version != VERSION {
                return Err(version_refusal(version));
            }
            let kind = Kind::parse(u16::from_be_bytes(head[2..4].try_into().unwrap()))?;
            let attempt = head[4..20].try_into().unwrap();
            let len = u32::from_be_bytes(head[20..].try_into().unwrap()) as usize;
            header(kind, attempt, len)?;
            let stale = expected.is_some_and(|expected| attempt != expected);
            if auth.is_none() && stale {
                return Err(invalid("invalid handshake attempt ID"));
            }
            let mut mac = if let Some(state) = auth.as_deref() {
                let mut sequence = [0; 8];
                read(&mut sequence)?;
                if u64::from_be_bytes(sequence) != state.sequence {
                    return Err(invalid("unexpected frame sequence number"));
                }
                Some(state.mac(&head, sequence))
            } else {
                None
            };
            if !(stale || kinds.contains(&kind) || kind == Kind::Error && mac.is_some()) {
                return Err(invalid(format!("unexpected {kind:?} frame")));
            }
            if auth.is_none() {
                let expected_len = match kind {
                    Kind::Challenge | Kind::Welcome => 32,
                    Kind::Authenticate => 64,
                    _ => return Err(invalid("invalid handshake kind")),
                };
                if len != expected_len {
                    return Err(invalid(format!("invalid {kind:?} handshake length")));
                }
            }
            let mut bytes = AlignedVec::new();
            if stale {
                // Authenticate stale frames without allocating or decoding their payloads.
                let mut scratch = [0; 8192];
                for offset in (0..len).step_by(scratch.len()) {
                    let n = (len - offset).min(scratch.len());
                    read(&mut scratch[..n])?;
                    mac.as_mut().unwrap().inner.update(&scratch[..n]);
                }
            } else {
                bytes.resize(len, 0);
                read(&mut bytes)?;
                if let Some(mac) = &mut mac {
                    mac.inner.update(&bytes);
                }
            }
            if let Some(mac) = mac {
                let mut tag = [0; 32];
                read(&mut tag)?;
                if !constant_time_eq(&tag, mac.finish()) {
                    return Err(invalid("invalid frame MAC"));
                }
                auth.as_deref_mut().unwrap().advance()?;
            }
            if stale {
                self.stale = self.stale.saturating_add(1);
                continue;
            }
            if self.stale > 0 {
                eprintln!("CLUSTER TCP: dropped {} stale frames", self.stale);
                self.stale = 0;
            }
            if kind == Kind::Error {
                let reason: String = decode::<String>(&bytes)?
                    .chars()
                    .filter(|c| !c.is_control())
                    .collect();
                return Err(io::Error::new(io::ErrorKind::InvalidData, Reported(reason)));
            }
            return Ok((attempt, kind, bytes));
        }
    }
}

pub(super) fn decode<T>(bytes: &AlignedVec) -> io::Result<T>
where
    T: Archive,
    T::Archived: for<'a> CheckBytes<HighValidator<'a, ArchiveError>>
        + Deserialize<T, Strategy<Pool, ArchiveError>>,
{
    use rkyv::validation::{Validator, archive::ArchiveValidator, shared::SharedValidator};
    let mut context = Validator::new(
        ArchiveValidator::with_max_depth(bytes, std::num::NonZeroUsize::new(64)),
        SharedValidator::new(),
    );
    let archived: &T::Archived =
        rkyv::api::access_with_context::<_, _, ArchiveError>(bytes, &mut context)
            .map_err(|e| invalid(e.to_string()))?;
    rkyv::api::deserialize_using(archived, &mut Pool::default())
        .map_err(|e: ArchiveError| invalid(e.to_string()))
}

struct Hmac {
    inner: Blake3Std,
    outer_pad: [u8; 64],
}

impl Hmac {
    fn new(key: &Digest32) -> Self {
        let mut inner = [0x36; 64];
        let mut outer = [0x5c; 64];
        for (i, b) in key.iter().enumerate() {
            inner[i] ^= b;
            outer[i] ^= b;
        }
        Self {
            inner: Blake3Std::new().chain_update(inner),
            outer_pad: outer,
        }
    }

    fn finish(self) -> Digest32 {
        Blake3Std::new()
            .chain_update(self.outer_pad)
            .chain_update(self.inner.finalize())
            .finalize()
            .into()
    }
}

/// HMAC over the version, both nonces, and the configured connection context.
/// Purpose 0 proves the worker's identity, 1 proves the coordinator's, and 2
/// derives a session key that neither peer sends.
fn authenticator(
    token: &Digest32,
    context: &Digest32,
    challenge: &Digest32,
    nonce: &Digest32,
    purpose: u8,
) -> Digest32 {
    let mut mac = Hmac::new(token);
    mac.inner.update(b"lambda-vm cluster TCP authentication");
    mac.inner.update(VERSION.to_be_bytes());
    mac.inner.update(context);
    mac.inner.update(challenge);
    mac.inner.update(nonce);
    mac.inner.update([purpose]);
    mac.finish()
}

fn constant_time_eq(actual: &[u8], expected: Digest32) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .fold(0, |diff, (a, b)| diff | (a ^ b))
            == 0
}

fn check_auth(actual: &[u8], expected: Digest32) -> io::Result<()> {
    if !constant_time_eq(actual, expected) {
        return Err(invalid(
            "peer authentication failed (token, build or topology mismatch)",
        ));
    }
    Ok(())
}

/// A peer refused at the handshake by what it runs. `why` is one word for the log: the release
/// files that differ, by their environment words, or [`BUILD_OR_SETTINGS`].
#[derive(Debug)]
pub(super) struct Refused {
    pub(super) why: String,
    error: String,
}

impl Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.error)
    }
}

impl std::error::Error for Refused {}

/// An authenticated peer's report that its part of the attempt failed, and why.
#[derive(Debug)]
pub(super) struct Reported(String);

impl Display for Reported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "peer refused attempt: {}", self.0)
    }
}

impl std::error::Error for Reported {}

/// The failed authentication covers the executable, the proof options, the guest, the topology
/// and the token together: it cannot say which of them differs.
pub(super) const BUILD_OR_SETTINGS: &str = "build-or-settings";

fn refused(why: String, error: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, Refused { why, error })
}

/// [`handshake`], its refusals ([`Refused`]) told apart from a connection that was lost.
pub(super) fn authenticate(
    stream: TcpStream,
    deadline: Instant,
    token: &Digest32,
    context: &Digest32,
    release: &ReleaseFiles,
    coordinator: bool,
) -> io::Result<Connection> {
    handshake(stream, deadline, token, context, release, coordinator).map_err(|error| {
        let known = error.get_ref().is_some_and(|e| e.is::<Refused>());
        if known || error.kind() != io::ErrorKind::InvalidData {
            return error;
        }
        refused(BUILD_OR_SETTINGS.into(), error.to_string())
    })
}

/// Authenticates the peer, then exchanges the release files both sides loaded (`release` is this
/// side's): a peer with another one is refused on both sides by the file's name. The context
/// cannot carry them: two contexts that differ only fail the authentication, without a reason.
fn handshake(
    stream: TcpStream,
    deadline: Instant,
    token: &Digest32,
    context: &Digest32,
    release: &ReleaseFiles,
    coordinator: bool,
) -> io::Result<Connection> {
    stream.set_nodelay(true)?;
    let mut reader = Reader {
        stream: &stream,
        auth: None,
        stale: 0,
    };
    let handshake = [0; 16];
    let (challenge, nonce) = if coordinator {
        let challenge = random()?;
        write_handshake(&stream, deadline, Kind::Challenge, &challenge)?;
        let (_, _, response) = reader.receive(deadline, Some(handshake), &[Kind::Authenticate])?;
        if response.len() != 64 {
            return Err(invalid("invalid authentication response length"));
        }
        let nonce = response[..32].try_into().unwrap();
        check_auth(
            &response[32..],
            authenticator(token, context, &challenge, &nonce, 0),
        )?;
        let welcome = authenticator(token, context, &challenge, &nonce, 1);
        write_handshake(&stream, deadline, Kind::Welcome, &welcome)?;
        (challenge, nonce)
    } else {
        let (_, _, challenge) = reader.receive(deadline, Some(handshake), &[Kind::Challenge])?;
        let challenge = challenge[..]
            .try_into()
            .map_err(|_| invalid("invalid challenge length"))?;
        let nonce = random()?;
        let mut response = [0; 64];
        response[..32].copy_from_slice(&nonce);
        response[32..].copy_from_slice(&authenticator(token, context, &challenge, &nonce, 0));
        write_handshake(&stream, deadline, Kind::Authenticate, &response)?;
        let (_, _, welcome) = reader.receive(deadline, Some(handshake), &[Kind::Welcome])?;
        check_auth(
            &welcome,
            authenticator(token, context, &challenge, &nonce, 1),
        )?;
        (challenge, nonce)
    };
    let key = authenticator(token, context, &challenge, &nonce, 2);
    let state = |direction| {
        Mutex::new(FrameAuth {
            key,
            direction,
            sequence: 0,
        })
    };
    let connection = Connection {
        stream,
        outgoing: state(u8::from(coordinator)),
        incoming: state(u8::from(!coordinator)),
    };
    connection.same_release(deadline, release, coordinator)?;
    Ok(connection)
}

pub(super) struct Connection {
    stream: TcpStream,
    incoming: Mutex<FrameAuth>,
    outgoing: Mutex<FrameAuth>,
}

impl Connection {
    /// The coordinator's list goes out behind its Welcome, so a worker's short handshake limit
    /// covers no further round trip. Both sides send theirs before they compare: each can name
    /// the file that differs.
    fn same_release(
        &self,
        deadline: Instant,
        release: &ReleaseFiles,
        coordinator: bool,
    ) -> io::Result<()> {
        let handshake = [0; 16];
        let send = || self.write_frame(deadline, Kind::Release, handshake, &release.to_bytes());
        let receive = || {
            let mut reader = self.reader();
            let (_, _, bytes) = reader.receive(deadline, Some(handshake), &[Kind::Release])?;
            ReleaseFiles::from_bytes(&bytes).map_err(invalid)
        };
        let (peer, who) = if coordinator {
            send()?;
            (receive()?, "worker")
        } else {
            let peer = receive()?;
            send()?;
            (peer, "coordinator")
        };
        release
            .same_as(&peer, who)
            .map_err(|error| refused(release.differing(&peer), error))?;
        if let Some(line) = release.unused_differ(&peer, who) {
            eprintln!("CLUSTER TCP: {line}");
        }
        Ok(())
    }

    pub fn session_keepalive(&self) -> io::Result<()> {
        use std::os::fd::AsRawFd;

        let set = |level, name, value: libc::c_int| {
            // SAFETY: the stream owns the fd and value is a live C int.
            let result = unsafe {
                libc::setsockopt(
                    self.stream.as_raw_fd(),
                    level,
                    name,
                    (&raw const value).cast(),
                    std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                )
            };
            if result == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        };
        set(libc::SOL_SOCKET, libc::SO_KEEPALIVE, 1)?;

        // Two seconds idle, then three probes one second apart. A dead peer
        // is detected in about five seconds, on the same scale as the default
        // startup window. Replacement admission is independent of these timers.
        #[cfg(any(target_os = "linux", target_os = "macos", target_os = "freebsd"))]
        {
            #[cfg(target_os = "macos")]
            let idle = libc::TCP_KEEPALIVE;
            #[cfg(not(target_os = "macos"))]
            let idle = libc::TCP_KEEPIDLE;
            set(libc::IPPROTO_TCP, idle, 2)?;
            set(libc::IPPROTO_TCP, libc::TCP_KEEPINTVL, 1)?;
            set(libc::IPPROTO_TCP, libc::TCP_KEEPCNT, 3)?;
        }
        Ok(())
    }

    pub fn reader(&self) -> Reader<'_> {
        Reader {
            stream: &self.stream,
            auth: Some(&self.incoming),
            stale: 0,
        }
    }

    pub fn close(&self) {
        let _ = self.stream.shutdown(Shutdown::Both);
    }

    pub fn write_frame(
        &self,
        deadline: Instant,
        kind: Kind,
        attempt: Attempt,
        payload: &[u8],
    ) -> io::Result<()> {
        self.write_frame_marked(deadline, kind, attempt, payload, None)
    }

    pub fn write_frame_marked(
        &self,
        deadline: Instant,
        kind: Kind,
        attempt: Attempt,
        payload: &[u8],
        mark: Option<(Clock, &dyn Display)>,
    ) -> io::Result<()> {
        let head = header(kind, attempt, payload.len())?;
        let mut state = self.outgoing.lock().unwrap();
        let sequence = state.sequence.to_be_bytes();
        let mut mac = state.mac(&head, sequence);
        mac.inner.update(payload);
        let tag = mac.finish();
        let start = mark.and_then(|(clock, _)| clock.sample());
        let written = write_parts(&self.stream, deadline, &[&head, &sequence, payload, &tag]);
        let end = mark.and_then(|(clock, _)| clock.sample());
        let result = written
            .inspect_err(|_| self.close())
            .and_then(|()| state.advance());
        drop(state);
        if let (Some((clock, stage)), Some(start), Some(end)) = (mark, start, end) {
            let bytes = payload.len();
            let wire_bytes = bytes + FRAME_OVERHEAD;
            clock.mark_with_at(
                format_args!("{stage}-write-start"),
                start,
                format_args!(" bytes={bytes} wire_bytes={wire_bytes}"),
            );
            let ok = result.is_ok();
            clock.mark_with_at(
                format_args!("{stage}-write-end"),
                end,
                format_args!(" bytes={bytes} wire_bytes={wire_bytes} ok={ok}"),
            );
        }
        result
    }

    pub fn send<T>(
        &self,
        deadline: Instant,
        attempt: Attempt,
        kind: Kind,
        value: &T,
    ) -> io::Result<()>
    where
        T: for<'a> Serialize<HighSerializer<AlignedVec, ArenaHandle<'a>, ArchiveError>>,
    {
        self.send_sized(deadline, attempt, kind, value).map(|_| ())
    }

    /// [`Self::send`], returning the frame's payload bytes.
    pub fn send_sized<T>(
        &self,
        deadline: Instant,
        attempt: Attempt,
        kind: Kind,
        value: &T,
    ) -> io::Result<usize>
    where
        T: for<'a> Serialize<HighSerializer<AlignedVec, ArenaHandle<'a>, ArchiveError>>,
    {
        self.send_sized_marked(deadline, attempt, kind, value, None)
    }

    pub fn send_sized_marked<T>(
        &self,
        deadline: Instant,
        attempt: Attempt,
        kind: Kind,
        value: &T,
        mark: Option<(Clock, &dyn Display)>,
    ) -> io::Result<usize>
    where
        T: for<'a> Serialize<HighSerializer<AlignedVec, ArenaHandle<'a>, ArchiveError>>,
    {
        let bytes = rkyv::to_bytes::<ArchiveError>(value).map_err(|e| invalid(e.to_string()))?;
        self.write_frame_marked(deadline, kind, attempt, &bytes, mark)?;
        Ok(bytes.len())
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::time::Duration;

    fn pair() -> (TcpStream, TcpStream) {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let sender = TcpStream::connect(server.local_addr().unwrap()).unwrap();
        let (receiver, _) = server.accept().unwrap();
        (sender, receiver)
    }

    fn deadline() -> Instant {
        Instant::now() + Duration::from_secs(2)
    }

    pub(in crate::block_whir::cluster) fn authenticated_pair() -> (Connection, Connection) {
        let (sender, receiver) = pair();
        let token = [1; 32];
        let context = [2; 32];
        std::thread::scope(|scope| {
            let sender = scope.spawn(|| {
                authenticate(
                    sender,
                    deadline(),
                    &token,
                    &context,
                    &Default::default(),
                    true,
                )
            });
            let receiver = authenticate(
                receiver,
                deadline(),
                &token,
                &context,
                &Default::default(),
                false,
            )
            .unwrap();
            (sender.join().unwrap().unwrap(), receiver)
        })
    }

    #[test]
    fn a_wrong_handshake_length_is_rejected_at_the_header() {
        let (coordinator, worker) = pair();
        (&coordinator)
            .write_all(&header(Kind::Challenge, [0; 16], 33).unwrap())
            .unwrap();
        let error = authenticate(
            worker,
            deadline(),
            &[1; 32],
            &[2; 32],
            &Default::default(),
            false,
        )
        .err()
        .expect("wrong challenge length");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("handshake length"), "{error}");
    }

    fn captured_frame(
        sender: &Connection,
        kind: Kind,
        attempt: Attempt,
        payload: &[u8],
    ) -> Vec<u8> {
        let state = sender.outgoing.lock().unwrap();
        let head = header(kind, attempt, payload.len()).unwrap();
        let sequence = state.sequence.to_be_bytes();
        let mut mac = state.mac(&head, sequence);
        mac.inner.update(payload);
        [&head[..], &sequence, payload, &mac.finish()].concat()
    }

    #[test]
    fn cluster_wire_refuses_an_unknown_kind_by_name() {
        let attempt = [7; 16];
        let unknown = Kind::Release as u16 + 1;
        let error = Kind::parse(unknown).unwrap_err();
        assert!(error.to_string().contains("unknown frame kind"), "{error}");
        let (sender, receiver) = authenticated_pair();
        let mut head = header(Kind::Finish, attempt, 0).unwrap();
        head[2..4].copy_from_slice(&unknown.to_be_bytes());
        (&sender.stream).write_all(&head).unwrap();
        sender.stream.shutdown(Shutdown::Write).unwrap();
        let error = receiver
            .reader()
            .receive(deadline(), None, &[Kind::Start])
            .unwrap_err();
        assert!(error.to_string().contains("unknown frame kind"), "{error}");
    }

    #[test]
    fn session_jobs_keep_frame_sequences_across_finish_and_idle() {
        let (coordinator, worker) = authenticated_pair();
        for n in 1..=2 {
            let attempt = [n; 16];
            coordinator
                .write_frame(deadline(), Kind::Job, attempt, &[n])
                .unwrap();
            let (got, bytes) = worker
                .reader()
                .wait_for_job(Duration::from_secs(1))
                .unwrap();
            assert_eq!((got, bytes.as_slice()), (attempt, &[n][..]));
            coordinator
                .write_frame(deadline(), Kind::Finish, attempt, &[])
                .unwrap();
            worker
                .reader()
                .receive(deadline(), Some(attempt), &[Kind::Finish])
                .unwrap();
            worker
                .write_frame(deadline(), Kind::Finish, attempt, &[])
                .unwrap();
            coordinator
                .reader()
                .receive(deadline(), Some(attempt), &[Kind::Finish])
                .unwrap();
        }
        // Each side's release list was its first frame.
        assert_eq!(coordinator.outgoing.lock().unwrap().sequence, 1 + 4);
        assert_eq!(worker.outgoing.lock().unwrap().sequence, 1 + 2);
    }

    /// A worker that loaded another release file than the coordinator, or none, is refused at
    /// connect by both sides, each naming the file; with the same files the session is kept.
    #[test]
    fn a_peer_with_other_release_files_is_refused_at_connect_by_name() {
        use crate::lfm::release_files::tests::with;
        let connect = |mine: &ReleaseFiles, theirs: &ReleaseFiles| {
            let (sender, receiver) = pair();
            std::thread::scope(|scope| {
                let coordinator = scope
                    .spawn(|| authenticate(sender, deadline(), &[1; 32], &[2; 32], mine, true));
                let worker = authenticate(receiver, deadline(), &[1; 32], &[2; 32], theirs, false);
                (coordinator.join().unwrap(), worker)
            })
        };
        let bundle = with(1, 7);
        let (coordinator, worker) = connect(&bundle, &bundle.clone());
        coordinator.unwrap();
        worker.unwrap();
        for other in [with(1, 8), ReleaseFiles::default()] {
            let (coordinator, worker) = connect(&bundle, &other);
            for (refused, peer) in [(coordinator, "worker"), (worker, "coordinator")] {
                let error = refused.err().expect("other release files");
                let why = error.get_ref().and_then(|e| e.downcast_ref::<Refused>());
                assert_eq!(why.unwrap().why, "LAMBDA_DESIGNB_KC_BUNDLE");
                let error = error.to_string();
                assert!(error.contains("LAMBDA_DESIGNB_KC_BUNDLE"), "{error}");
                assert!(error.contains(&format!("the {peer} has")), "{error}");
            }
        }
    }

    /// A worker of another build (another context) is a refusal, not a lost connection.
    #[test]
    fn a_worker_of_another_build_is_refused_without_a_file_name() {
        let (sender, receiver) = pair();
        let none = ReleaseFiles::default();
        std::thread::scope(|scope| {
            scope.spawn(|| authenticate(receiver, deadline(), &[1; 32], &[3; 32], &none, false));
            let error = authenticate(sender, deadline(), &[1; 32], &[2; 32], &none, true)
                .err()
                .expect("another context");
            let why = error.get_ref().and_then(|e| e.downcast_ref::<Refused>());
            assert_eq!(why.unwrap().why, BUILD_OR_SETTINGS);
        });
    }

    /// Both roles refuse the previous frame version before reading a payload.
    #[test]
    fn a_frame_of_the_previous_version_is_refused_by_name_at_the_handshake() {
        assert_eq!(FORMAT, 14);
        #[cfg(not(any(
            feature = "blake2b-256",
            feature = "blake2b-320",
            feature = "ext4",
            feature = "security-160"
        )))]
        assert_eq!(VERSION, 14, "the default suite's version word is today's");
        for (as_coordinator, kind, len) in
            [(false, Kind::Challenge, 32), (true, Kind::Authenticate, 64)]
        {
            let (remote, local) = pair();
            let mut head = header(kind, [0; 16], len).unwrap();
            head[..2].copy_from_slice(&(13 | u16::from(SUITE) << 8).to_be_bytes());
            (&remote).write_all(&head).unwrap();
            remote.shutdown(Shutdown::Write).unwrap();
            let error = authenticate(
                local,
                deadline(),
                &[1; 32],
                &[2; 32],
                &Default::default(),
                as_coordinator,
            )
            .err()
            .expect("a version-13 handshake frame");
            assert!(
                error.to_string().contains(&format!(
                    "unsupported frame version {}; this build speaks {VERSION}",
                    13 | u16::from(SUITE) << 8
                )),
                "{error}"
            );
        }
    }

    /// A peer built for another proof suite (another hash, digest width,
    /// extension degree or security posture, the same frame layout) is
    /// refused by name on the first handshake frame, in both roles, before
    /// any payload: a coordinator and a worker of different suites never reach
    /// Start or a resident Job.
    #[test]
    fn a_peer_of_another_proof_suite_is_refused_by_name_at_the_handshake() {
        // Same digest width (BLAKE2b-256 against the default, or the reverse),
        // the 160-bit suite against this one, and the extension degree alone.
        for peer in [SUITE ^ 0b0001, SUITE ^ 0b1110, SUITE ^ 0b0100] {
            assert_ne!(peer, SUITE);
            for (as_coordinator, kind, len) in
                [(false, Kind::Challenge, 32), (true, Kind::Authenticate, 64)]
            {
                let (remote, local) = pair();
                let mut head = header(kind, [0; 16], len).unwrap();
                head[..2].copy_from_slice(&(FORMAT | u16::from(peer) << 8).to_be_bytes());
                (&remote).write_all(&head).unwrap();
                (&remote).write_all(&vec![0; len]).unwrap();
                remote.shutdown(Shutdown::Write).unwrap();
                let error = authenticate(
                    local,
                    deadline(),
                    &[1; 32],
                    &[2; 32],
                    &Default::default(),
                    as_coordinator,
                )
                .err()
                .expect("a handshake frame of another suite");
                let want = format!(
                    "peer proves the {} suite; this build proves the {} suite",
                    suite_name(peer),
                    suite_name(SUITE)
                );
                assert!(error.to_string().contains(&want), "{error}");
            }
        }
        assert_eq!(suite_name(0), "default");
        assert_eq!(suite_name(0b1110), "blake2b-320,ext4,security-160");
        #[cfg(all(feature = "blake2b-320", feature = "ext4", feature = "security-160"))]
        assert_eq!(SUITE, 0b1110, "the 160-bit build's suite");
    }

    #[test]
    fn cluster_wire_refuses_bad_headers_and_truncated_payloads() {
        let attempt = [7; 16];
        let valid = header(Kind::Committed, attempt, 100).unwrap();
        // The next frame's sequence (the release lists were the first), then a cut payload.
        let mut cut = [0; 20];
        cut[..8].copy_from_slice(&1u64.to_be_bytes());
        for (head, body, expected) in [
            (&valid[..10], &[][..], "end"),
            (&valid[..], &cut[..], "end"),
            (
                &{
                    let mut h = valid;
                    h[1] ^= 1;
                    h
                }[..],
                &[][..],
                "version",
            ),
            (
                &{
                    let mut h = valid;
                    h[20..].copy_from_slice(&u32::MAX.to_be_bytes());
                    h
                }[..],
                &[][..],
                "length",
            ),
        ] {
            let (sender, receiver) = authenticated_pair();
            (&sender.stream).write_all(head).unwrap();
            (&sender.stream).write_all(body).unwrap();
            sender.stream.shutdown(Shutdown::Write).unwrap();
            let error = receiver
                .reader()
                .receive(deadline(), Some(attempt), &[Kind::Committed])
                .unwrap_err();
            if expected == "end" {
                assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
            } else {
                assert!(error.to_string().contains(expected), "{error}");
            }
        }
    }

    #[test]
    fn cluster_wire_drops_authenticated_stale_frames_and_checks_payloads() {
        let (sender, receiver) = authenticated_pair();
        let attempt = [7; 16];
        sender
            .write_frame(deadline(), Kind::Committed, [8; 16], &[1])
            .unwrap();
        sender
            .send(deadline(), attempt, Kind::Committed, &vec![1u64, 2, 3])
            .unwrap();
        let mut reader = receiver.reader();
        let (_, _, bytes) = reader
            .receive(deadline(), Some(attempt), &[Kind::Committed])
            .unwrap();
        assert_eq!(decode::<Vec<u64>>(&bytes).unwrap(), [1, 2, 3]);
        sender
            .write_frame(deadline(), Kind::Committed, attempt, &[1])
            .unwrap();
        let (_, _, bytes) = reader
            .receive(deadline(), Some(attempt), &[Kind::Committed])
            .unwrap();
        assert!(decode::<Vec<u64>>(&bytes).is_err());
    }

    #[test]
    fn cluster_wire_refuses_tampered_frames() {
        for attempt in [[7; 16], [8; 16]] {
            let (sender, receiver) = authenticated_pair();
            let mut frame = captured_frame(&sender, Kind::Result, attempt, &[1, 2, 3]);
            frame[HEADER + 8] ^= 1;
            (&sender.stream).write_all(&frame).unwrap();
            let error = receiver
                .reader()
                .receive(deadline(), Some([7; 16]), &[Kind::Result])
                .unwrap_err();
            assert!(error.to_string().contains("frame MAC"), "{error}");
        }
    }

    #[test]
    fn cluster_wire_refuses_replayed_and_out_of_order_frames() {
        let (sender, receiver) = authenticated_pair();
        let attempt = [7; 16];
        let mut reader = receiver.reader();
        let old = captured_frame(&sender, Kind::Result, attempt, &[1, 2, 3]);
        for _ in 0..2 {
            (&sender.stream).write_all(&old).unwrap();
        }
        reader
            .receive(deadline(), Some(attempt), &[Kind::Result])
            .unwrap();
        let error = reader
            .receive(deadline(), Some(attempt), &[Kind::Result])
            .unwrap_err();
        assert!(error.to_string().contains("sequence number"), "{error}");

        let (sender, receiver) = authenticated_pair();
        let next_attempt = [8; 16];
        let mut old = old;
        old[4..20].copy_from_slice(&next_attempt);
        (&sender.stream).write_all(&old).unwrap();
        let error = receiver
            .reader()
            .receive(deadline(), Some(next_attempt), &[Kind::Result])
            .unwrap_err();
        assert!(error.to_string().contains("frame MAC"), "{error}");

        let (sender, receiver) = authenticated_pair();
        sender.outgoing.lock().unwrap().advance().unwrap();
        sender
            .write_frame(deadline(), Kind::Result, attempt, &[1, 2, 3])
            .unwrap();
        let error = receiver
            .reader()
            .receive(deadline(), Some(attempt), &[Kind::Result])
            .unwrap_err();
        assert!(error.to_string().contains("sequence number"), "{error}");
    }

    #[test]
    fn cluster_wire_only_reports_authenticated_error_text_without_controls() {
        let (sender, receiver) = pair();
        let reason = rkyv::to_bytes::<ArchiveError>(&String::from("hello\x1b\nworld")).unwrap();
        write_handshake(&sender, deadline(), Kind::Error, &reason).unwrap();
        let error = authenticate(
            receiver,
            deadline(),
            &[0; 32],
            &[0; 32],
            &Default::default(),
            false,
        )
        .err()
        .unwrap();
        assert_eq!(error.to_string(), "unexpected Error frame");

        let (sender, receiver) = authenticated_pair();
        sender
            .write_frame(deadline(), Kind::Error, [7; 16], &reason)
            .unwrap();
        let error = receiver
            .reader()
            .receive(deadline(), Some([7; 16]), &[Kind::Result])
            .unwrap_err();
        assert_eq!(error.to_string(), "peer refused attempt: helloworld");
    }

    /// With the compact-counts knob off the coordinator asks for the dense
    /// kind only, and an authenticated compact frame is refused before its
    /// payload is decoded.
    #[test]
    fn cluster_wire_refuses_a_compact_counts_frame_it_did_not_ask_for() {
        let (sender, receiver) = authenticated_pair();
        sender
            .write_frame(deadline(), Kind::CompactRangeCounts, [7; 16], &[1, 2, 3])
            .unwrap();
        let error = receiver
            .reader()
            .receive(deadline(), Some([7; 16]), &[Kind::RangeCounts])
            .unwrap_err();
        assert_eq!(error.to_string(), "unexpected CompactRangeCounts frame");
    }

    #[test]
    fn cluster_wire_deadline_covers_the_entire_frame() {
        let (sender, receiver) = authenticated_pair();
        let attempt = [7; 16];
        (&sender.stream)
            .write_all(&header(Kind::Committed, attempt, 100).unwrap())
            .unwrap();
        let start = Instant::now();
        let error = receiver
            .reader()
            .receive(
                start + Duration::from_millis(80),
                Some(attempt),
                &[Kind::Committed],
            )
            .unwrap_err();
        assert!(matches!(
            error.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        ));
        assert!(start.elapsed() < Duration::from_secs(1));
    }
}
