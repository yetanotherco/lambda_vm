//! Local compiled-program archives. File identity includes the release and the full in-memory key.

use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use rkyv::{
    Archive, Deserialize, Serialize,
    rancor::Error,
    util::AlignedVec,
    with::{InlineAsBox, With},
};

use super::{
    builder::ArenaSchema,
    compiler::{ColumnGroup, LfmColumnGroups, LfmProgram, NUM_CHIPS},
    instr::Instr,
    program_cache::ProgramKey,
};
use crate::tables::types::FE;

const MAGIC: &[u8] = b"LAMBDA-LEVEL-PROGRAM\0\x01";
const INSTRS_PER_FRAME: usize = 65_536;
const FELTS_PER_FRAME: usize = 1 << 20;
const MAX_FRAME_BYTES: usize = 128 << 20;
static DIRECTORY: OnceLock<PathBuf> = OnceLock::new();
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

pub(super) fn configure(path: &Path) -> io::Result<()> {
    std::fs::create_dir_all(path)?;
    DIRECTORY
        .set(path.canonicalize()?)
        .map_err(|_| io::Error::other("program disk cache already configured"))
}

fn cache_path(key: &ProgramKey) -> Option<PathBuf> {
    let release = super::route2_key::chain_code();
    let digest = ProgramKey::of("level-program-file-v1", &[&release, &key.bytes()]);
    let name: String = digest.bytes().iter().map(|b| format!("{b:02x}")).collect();
    Some(DIRECTORY.get()?.join(format!("{name}.lfmp")))
}

fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}

fn checksum(bytes: &[u8]) -> [u8; 32] {
    use digest::Update;
    let mut hash = crypto::hash::blake3::Blake3Std::new();
    hash.update(bytes);
    hash.finalize_digest()
}

fn write_frame(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(invalid("program cache frame exceeds size limit"));
    }
    out.write_all(&(bytes.len() as u64).to_le_bytes())?;
    out.write_all(&checksum(bytes))?;
    out.write_all(bytes)
}

fn read_frame(input: &mut impl Read) -> io::Result<AlignedVec> {
    let mut size = [0; 8];
    input.read_exact(&mut size)?;
    let size = usize::try_from(u64::from_le_bytes(size)).map_err(invalid)?;
    if size > MAX_FRAME_BYTES {
        return Err(invalid("program cache frame exceeds size limit"));
    }
    let mut expected = [0; 32];
    input.read_exact(&mut expected)?;
    let mut bytes = AlignedVec::with_capacity(size);
    bytes.resize(size, 0);
    input.read_exact(&mut bytes)?;
    if checksum(&bytes) != expected {
        return Err(invalid("program cache checksum mismatch"));
    }
    Ok(bytes)
}

#[derive(Archive, Deserialize, Serialize)]
struct ProgramShape {
    num_addrs: u64,
    public_len: u32,
    greedy_lean_tail: bool,
    lean_tail: Option<u32>,
    arena_lens: Vec<u32>,
    marks: Vec<u32>,
    instrs: usize,
    columns: [(usize, usize, usize); NUM_CHIPS],
}

fn write_program(
    out: &mut impl Write,
    key: &ProgramKey,
    program: &LfmProgram,
    marks: &[u32],
) -> io::Result<()> {
    out.write_all(MAGIC)?;
    out.write_all(&super::route2_key::chain_code())?;
    out.write_all(&key.bytes())?;
    let groups = program.groups.as_array();
    let shape = ProgramShape {
        num_addrs: program.num_addrs,
        public_len: program.public_len,
        greedy_lean_tail: program.greedy_lean_tail,
        lean_tail: program.lean_tail,
        arena_lens: program.arena_schema.lens.clone(),
        marks: marks.to_vec(),
        instrs: program.instrs.len(),
        columns: groups.map(|g| (g.width, g.real_rows, g.padded_rows)),
    };
    write_frame(out, &rkyv::to_bytes::<Error>(&shape).map_err(invalid)?)?;
    for chunk in program.instrs.chunks(INSTRS_PER_FRAME) {
        let view = With::<_, InlineAsBox>::cast(&chunk);
        write_frame(out, &rkyv::to_bytes::<Error>(view).map_err(invalid)?)?;
    }
    for group in groups {
        for chunk in group.data.chunks(FELTS_PER_FRAME) {
            let view = With::<_, InlineAsBox>::cast(&chunk);
            write_frame(out, &rkyv::to_bytes::<Error>(view).map_err(invalid)?)?;
        }
    }
    Ok(())
}

fn read_program(input: &mut impl Read, key: &ProgramKey) -> io::Result<(LfmProgram, Vec<u32>)> {
    let mut magic = [0; MAGIC.len()];
    let mut release = [0; 32];
    let mut recorded_key = [0; 32];
    input.read_exact(&mut magic)?;
    input.read_exact(&mut release)?;
    input.read_exact(&mut recorded_key)?;
    if magic != MAGIC || release != super::route2_key::chain_code() || recorded_key != key.bytes() {
        return Err(invalid("program cache identity mismatch"));
    }
    let shape: ProgramShape = rkyv::from_bytes::<_, Error>(&read_frame(input)?).map_err(invalid)?;
    if shape.marks.len() < 2
        || shape.marks.last() != shape.arena_lens.first()
        || !shape.marks.windows(2).all(|pair| pair[0] <= pair[1])
        || shape.num_addrs > (shape.instrs as u64).saturating_mul(64)
    {
        return Err(invalid("program cache has invalid arena marks"));
    }
    let mut instrs = Vec::new();
    while instrs.len() < shape.instrs {
        let chunk: Box<[Instr]> =
            rkyv::from_bytes::<_, Error>(&read_frame(input)?).map_err(invalid)?;
        if chunk.len() != (shape.instrs - instrs.len()).min(INSTRS_PER_FRAME) {
            return Err(invalid("program cache instruction count mismatch"));
        }
        instrs.extend(chunk.into_vec());
    }
    let mut columns = Vec::with_capacity(NUM_CHIPS);
    for (width, real_rows, padded_rows) in shape.columns {
        let len = width
            .checked_mul(padded_rows)
            .ok_or_else(|| invalid("program cache column size overflow"))?;
        if real_rows > padded_rows {
            return Err(invalid("program cache column has invalid rows"));
        }
        let mut data = Vec::new();
        while data.len() < len {
            let chunk: Box<[FE]> =
                rkyv::from_bytes::<_, Error>(&read_frame(input)?).map_err(invalid)?;
            if chunk.len() != (len - data.len()).min(FELTS_PER_FRAME) {
                return Err(invalid("program cache column length mismatch"));
            }
            data.extend(chunk.into_vec());
        }
        columns.push(ColumnGroup {
            width,
            real_rows,
            padded_rows,
            data,
        });
    }
    if input.read(&mut [0u8; 1])? != 0 {
        return Err(invalid("trailing bytes in program cache"));
    }
    let groups = LfmColumnGroups::from_array(
        columns
            .try_into()
            .map_err(|_| invalid("program cache chip count mismatch"))?,
    );
    let program = LfmProgram {
        instrs,
        num_addrs: shape.num_addrs,
        arena_schema: ArenaSchema {
            lens: shape.arena_lens,
        },
        public_len: shape.public_len,
        groups,
        greedy_lean_tail: shape.greedy_lean_tail,
        lean_tail: shape.lean_tail,
    };
    Ok((program, shape.marks))
}

pub(super) fn load(key: &ProgramKey) -> Option<(LfmProgram, Vec<u32>)> {
    let path = cache_path(key)?;
    let start = std::time::Instant::now();
    match File::open(&path).and_then(|file| read_program(&mut BufReader::new(file), key)) {
        Ok(program) => {
            eprintln!(
                "L1CACHE disk read {} {:.3}s",
                key.short(),
                start.elapsed().as_secs_f64()
            );
            Some(program)
        }
        Err(error) => {
            if error.kind() != io::ErrorKind::NotFound {
                eprintln!("L1CACHE disk read {} failed: {error}", key.short());
            }
            None
        }
    }
}

pub(super) fn save(key: &ProgramKey, program: &LfmProgram, marks: &[u32]) {
    let Some(path) = cache_path(key) else {
        return;
    };
    let nonce = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp-{}-{nonce}", std::process::id()));
    let started = std::time::Instant::now();
    let result = (|| {
        let file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        let result = (|| {
            let mut out = BufWriter::new(file);
            write_program(&mut out, key, program, marks)?;
            out.flush()?;
            out.get_ref().sync_all()?;
            std::fs::rename(&tmp, &path)?;
            Ok::<(), io::Error>(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    })();
    match result {
        Ok(()) => eprintln!(
            "L1CACHE disk write {} {:.3}s",
            key.short(),
            started.elapsed().as_secs_f64()
        ),
        Err(error) => eprintln!("L1CACHE disk write {} failed: {error}", key.short()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_program_archive_round_trip_and_corruption() {
        let mut builder = super::super::builder::LfmBuilder::new();
        builder.declare_arena(0);
        let one = builder.felt_const(FE::from(1u64));
        builder.public(one.as_cell());
        let program = super::super::compiler::compile(builder.finish());
        let key = ProgramKey::of("program-cache-test", &[b"round-trip"]);
        let mut bytes = Vec::new();
        write_program(&mut bytes, &key, &program, &[0, 0]).unwrap();
        let (restored, marks) = read_program(&mut &bytes[..], &key).unwrap();
        assert_eq!(marks, [0, 0]);
        assert_eq!(program.instrs, restored.instrs);
        for (a, b) in program
            .groups
            .as_array()
            .into_iter()
            .zip(restored.groups.as_array())
        {
            assert_eq!(
                (a.width, a.real_rows, a.padded_rows, &a.data),
                (b.width, b.real_rows, b.padded_rows, &b.data)
            );
        }
        let end = bytes.len() - 1;
        bytes[end] ^= 1;
        assert!(read_program(&mut &bytes[..], &key).is_err());
    }
}
