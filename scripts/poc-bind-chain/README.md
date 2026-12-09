# Bind-chain lab read-out scripts (measure only)

Report: thoughts/zf/design/D-BIND-CHAIN-fable.md. Data pack: thoughts/zf/data/bind-chain/.

- `py/stages.py` parses `CLUSTER STAGE` lines; `chain.py`, `split.py`, `leaf.py` tabulate the live pair's logs (run from
  a directory holding the coordinator's log as `A.log` and the worker's as `B.log`); `pack.py` writes the data pack's
  CSVs; `lab.py NAME=tag,tag ...` tabulates lab arms from `../runs/<tag>/{coordinator,worker}.log`; `comp.py` the
  compression arms; `whatif*.py` replay the live blocks with modelled cuts and re-sort them.
- `queues/` are the lab's queues of 2026-12-09, one invocation a line:
  `tag|binary sha|cut|block|runs|compression|coordinator env|worker env`. The runner itself (box addresses) is not here.
- PoC switches, env words read by the machine they are set on: `POC_BIND_GLOBALS`, `POC_BIND_GLOBALS_FIXED`,
  `POC_BIND_WLEAF`, `POC_BIND_LEAFCARD`, `POC_BIND_ADMIT`, `POC_BIND_LEANFILL`, `POC_BIND_WRAPCLAIMS`,
  `POC_BIND_SETUP=laps|cache`.
