use lambda_vm_prover::lfm::{levels, levels_file::BlockLevelsFile, wire};
use std::{fs, path::PathBuf};

fn main() {
    let mut args = std::env::args_os().skip(1);
    let elf = fs::read(args.next().unwrap()).unwrap();
    let directory = PathBuf::from(args.next().unwrap());
    fs::create_dir_all(&directory).unwrap();
    let run = levels::prove_blake3_block_levels(&elf, &[]).unwrap();
    assert_eq!(run.proofs.len(), 2);
    let base = rkyv::to_bytes::<rkyv::rancor::Error>(&run.base_proof).unwrap();
    fs::write(directory.join("base"), &base[..]).unwrap();
    for (i, proof) in run.proofs.iter().enumerate() {
        fs::write(directory.join(format!("level{}", i + 1)), wire::encode(proof)).unwrap();
    }
    let file = BlockLevelsFile::of_run(&run).unwrap();
    assert_eq!(file.last_level[4], 3);
    let file = file.to_bytes().unwrap();
    BlockLevelsFile::from_bytes(&file).unwrap().verify(&elf).unwrap();
    fs::write(directory.join("file"), file).unwrap();
}
