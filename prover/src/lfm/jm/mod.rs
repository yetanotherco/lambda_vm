//! Experiment J-3 (test-only, never a proof format): a small recursion machine
//! with a counted loop, a call that returns a value and a read at an address
//! known only at run time, proved and verified.
//!
//! - [`rom`]: the program as one table a chip, and its static checker;
//! - [`exec`]: the interpreter (rows by chip), and the witness counts;
//! - [`air`]: the chips, the fixed tables, prove, verify, and a native list of
//!   every rule a set of tables breaks;
//! - [`tests`]: the program, honest runs, forgeries, timing.

mod air;
mod exec;
mod rom;
mod tests;
