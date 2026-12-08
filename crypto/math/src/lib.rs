#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod errors;
pub mod field;
pub mod traits;
pub mod unsigned_integer;

// These modules don't work in no-std mode
#[cfg(feature = "std")]
pub mod env_word;
pub mod fft;
#[cfg(feature = "alloc")]
pub mod polynomial;
#[cfg(feature = "std")]
pub mod trace;
#[cfg(feature = "std")]
pub mod thread;

#[cfg(test)]
pub mod tests;
