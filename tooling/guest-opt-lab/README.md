# Guest optimisation lab (measure-only, 2026-12-09)

Probe code behind `thoughts/zf/design/D-GUEST-OPT-fable.md` (notes repository). Nothing here is
meant to merge.

- `box/`: scripts that ran on the measurement box under `/root/zf/guestopt` (guest builds by path
  against a GP2 source tree, cycle counts, the per-function profile, proving series, the code census).
- `*.py`: analysis on the laptop (component classification from per-pc inline chains, the live
  seconds-per-cycle fits, dictionary coverage, table and dictionary generators).
- `executor/examples/gp2_keccak_dups.rs`: every Keccak call of a run by input content (repeats).
- `executor/programs/rust/ethrex_gp2/src/code_table.rs` (feature `code-table`) and `code_dict.rs`
  (feature `code-dict`): the two known-code prototypes. Their `.bin`/`.idx` data files are
  generated (`mk-code-table.py`, `mk-code-dict.py`) and not committed.

The GP2 side is on the fork branch `lambda-vm/gp2-opt-poc` (worktree `ext/ethrex-gp2-optlab`).
