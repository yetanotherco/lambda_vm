#!/usr/bin/env python3
# Host-only measurement patch: which witness entries (state nodes, codes) a native GP2 run reaches.
import sys
from pathlib import Path
root = Path(sys.argv[1]) / 'crates/guest-program-v2/crates'
w = root / 'trie/src/witness.rs'
s = w.read_text()
hook = '''
/// Measurement only (host): entries supplied and entries reached, by where their bytes lie.
pub mod usage {
    extern crate std;
    use std::collections::HashSet;
    use std::sync::Mutex;
    pub static NODES: Mutex<Option<HashSet<(usize, usize)>>> = Mutex::new(None);
    pub static CODES: Mutex<Option<HashSet<(usize, usize)>>> = Mutex::new(None);
    pub static NODES_HIT: Mutex<Option<HashSet<(usize, usize)>>> = Mutex::new(None);
    pub static CODES_HIT: Mutex<Option<HashSet<(usize, usize)>>> = Mutex::new(None);
    pub fn add(set: &Mutex<Option<HashSet<(usize, usize)>>>, bytes: &[u8]) {
        set.lock().unwrap().get_or_insert_with(HashSet::new).insert((bytes.as_ptr() as usize, bytes.len()));
    }
    fn perms(set: &HashSet<(usize, usize)>) -> (usize, usize, usize) {
        (set.len(), set.iter().map(|e| e.1).sum(), set.iter().map(|e| e.1 / 136 + 1).sum())
    }
    pub fn report() {
        let empty = HashSet::new();
        for (name, all, hit) in [("nodes", &NODES, &NODES_HIT), ("codes", &CODES, &CODES_HIT)] {
            let all = all.lock().unwrap(); let hit = hit.lock().unwrap();
            let all = all.as_ref().unwrap_or(&empty); let hit = hit.as_ref().unwrap_or(&empty);
            let missed: HashSet<(usize, usize)> = all.difference(hit).copied().collect();
            let (a, ab, ap) = perms(all); let (h, hb, hp) = perms(hit); let (m, mb, mp) = perms(&missed);
            std::println!("USAGE {name}: supplied {a} entries {ab} B {ap} perms; reached {h} entries {hb} B {hp} perms; never reached {m} entries {mb} B {mp} perms");
        }
    }
}
'''
anchor = "impl<'a> WitnessIndex<'a> {\n    /// Hashes every non-empty entry once;"
assert s.count(anchor) == 1
s = s.replace(anchor, hook + anchor)
a2 = "        crypto::profile_scope!(WitnessIndex);\n"
assert s.count(a2) == 1
s = s.replace(a2, a2 + "        for e in state.clone() { usage::add(&usage::NODES, e); }\n        for e in codes.clone() { usage::add(&usage::CODES, e); }\n")
a3 = '''            || KeccakKey(B256(*hash)),
        )?;
        Some((index, *entry))'''
assert s.count(a3) == 1
s = s.replace(a3, '''            || KeccakKey(B256(*hash)),
        )?;
        usage::add(&usage::NODES_HIT, entry.bytes);
        Some((index, *entry))''')
a4 = "        self.codes.get(hash).copied()\n"
assert s.count(a4) == 1
s = s.replace(a4, "        let code = self.codes.get(hash).copied();\n        if let Some(code) = code { usage::add(&usage::CODES_HIT, code); }\n        code\n")
w.write_text(s)
l = root / 'stateless/src/lib.rs'
s = l.read_text()
a5 = "pub fn run_with_stage<C: Crypto>(input: &[u8], crypto: &C) -> ([u8; OUTPUT_SIZE], Stage) {\n    run_with_diff(input, crypto, |_| {})\n}"
assert s.count(a5) == 1
s = s.replace(a5, "pub fn run_with_stage<C: Crypto>(input: &[u8], crypto: &C) -> ([u8; OUTPUT_SIZE], Stage) {\n    let out = run_with_diff(input, crypto, |_| {});\n    trie::witness::usage::report();\n    out\n}")
l.write_text(s)
print('patched')
