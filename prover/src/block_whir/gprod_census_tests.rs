//! Laptop census for the product-tree lever (GKR-PRODUCT-TREES.md): every
//! declared bus site of every table of a release statement, with its group,
//! height, bus, side, multiplicity and the table's chunking, one TSV line a
//! (table, site). Reads published headers only; builds no trace.

use stark::multilinear_table::{ArgueShape, chunking};
use stark::traits::AIR;

#[test]
#[ignore = "census: needs GPROD_ELF + GPROD_FILES"]
fn gprod_bus_census() {
    use crate::lfm::levels_file::BlockLevelsFile;
    let elf = std::fs::read(std::env::var("GPROD_ELF").expect("GPROD_ELF")).expect("elf");
    let format = super::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let mut kinds_seen = std::collections::BTreeSet::new();
    for path in std::env::var("GPROD_FILES")
        .expect("GPROD_FILES")
        .split(':')
    {
        let bytes = std::fs::read(path).expect("proof");
        let file = BlockLevelsFile::from_published(&bytes, None)
            .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
            .expect("decode")
            .1;
        let statement = file.statement.view();
        let frame = super::verifier::block_frame(statement, &elf, &opts, &format).expect("frame");
        let pack = match frame.config.format.argue {
            multilinear::whir_chain::ArgueFormat::Batched { pack, .. } => pack,
            _ => panic!("batched"),
        };
        let refs = frame.airs.air_refs();
        let block = path.rsplit('_').next().unwrap_or(path);
        println!("GPROD pack {pack:?} groups {}", file.statement.groups.len());
        for (g, group) in file.statement.groups.iter().enumerate() {
            for &t in group {
                let t = t as usize;
                let r = refs[t];
                let (width, vars) = frame.shapes[t];
                let layout = crate::multilinear_prove::layout_of(r, width, vars).expect("layout");
                let st = layout.statement();
                let shape = ArgueShape::of(&st);
                let ch = chunking(&shape, pack);
                let name = r.name();
                let kind: String = name.split('[').next().unwrap_or(&name).to_string();
                for (s, i) in r.bus_interactions().iter().enumerate() {
                    let bus = crate::tables::types::BusId::try_from(i.bus_id)
                        .map(|b| b.name().to_string())
                        .unwrap_or_else(|_| format!("bus{}", i.bus_id));
                    println!(
                        "GPROD\t{block}\t{g}\t{t}\t{kind}\t{vars}\t{}\t{}\t{}\t{s}\t{bus}\t{}\t{:?}",
                        r.bus_interactions().len(),
                        ch.count,
                        ch.slot_vars,
                        if i.is_sender { "S" } else { "R" },
                        i.multiplicity,
                    );
                }
                if kinds_seen.insert(kind.clone()) {
                    println!("GPROD_KIND\t{kind}\t{name}");
                }
            }
        }
    }
}
