//! Tool branch only: `wsize_census <compression> <tiers>...` prints the last level's size bounds
//! over each release tier file ([`lambda_vm_prover::lfm::wsize::census`]).

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, code, files @ ..] = args.as_slice() else {
        panic!("usage: wsize_census <compression> <tiers>...");
    };
    for path in files {
        let bytes = std::fs::read(path).expect("the tier file reads");
        lambda_vm_prover::lfm::wsize::census(path, &bytes, code).expect("census");
    }
}
