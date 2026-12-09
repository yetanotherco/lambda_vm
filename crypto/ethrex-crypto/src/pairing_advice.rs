//! Private GP2 pairing advice. The records are hints for individual invocations.

use core::cell::Cell;

use crate::bn254::Witness as BnWitness;
use crate::kzg_fast::Fp12 as BlsRoot;

pub const PAYLOAD_LEN: usize = 576;
pub const RECORD_LEN: usize = 8 + PAYLOAD_LEN;
pub const MAX_PRIVATE_INPUT_LEN: usize = 512 * 1024 * 1024;
const MAGIC: &[u8; 4] = b"LPR1";

#[derive(Clone, Copy)]
#[repr(u8)]
pub enum Operation {
    Bn254 = 0x08,
    Kzg = 0x0a,
    Bls = 0x0f,
}

impl Operation {
    fn known(tag: u8) -> bool {
        [Self::Bn254 as u8, Self::Kzg as u8, Self::Bls as u8].contains(&tag)
    }
}

/// Borrow the original input and the optional record suffix. A bad inner
/// length is a framing error; malformed records are handled by the cursor.
pub fn split_input(input: &[u8]) -> Option<(&[u8], &[u8])> {
    let Some(envelope) = input.strip_prefix(MAGIC) else {
        return Some((input, &[]));
    };
    let (len, body) = envelope.split_first_chunk::<4>()?;
    body.split_at_checked(u32::from_le_bytes(*len) as usize)
}

#[cfg(all(
    not(target_arch = "riscv64"),
    any(test, feature = "pairing-witness-host")
))]
pub fn encode_record(ordinal: u32, op: Operation, payload: &[u8; PAYLOAD_LEN]) -> [u8; RECORD_LEN] {
    let mut record = [0; RECORD_LEN];
    record[..4].copy_from_slice(&ordinal.to_le_bytes());
    record[4] = op as u8;
    record[8..].copy_from_slice(payload);
    record
}

#[cfg(all(
    not(target_arch = "riscv64"),
    any(test, feature = "pairing-witness-host")
))]
pub fn enrich_input(legacy: Vec<u8>, records: &[[u8; RECORD_LEN]]) -> Vec<u8> {
    if records.is_empty() {
        return legacy;
    }
    let Ok(inner_len) = u32::try_from(legacy.len()) else {
        return legacy;
    };
    let Some(total_len) = records
        .len()
        .checked_mul(RECORD_LEN)
        .and_then(|len| len.checked_add(legacy.len()))
        .and_then(|len| len.checked_add(8))
        .filter(|&len| len <= MAX_PRIVATE_INPUT_LEN)
    else {
        return legacy;
    };
    let mut input = Vec::with_capacity(total_len);
    input.extend_from_slice(MAGIC);
    input.extend_from_slice(&inner_len.to_le_bytes());
    input.extend_from_slice(&legacy);
    input.extend_from_slice(records.as_flattened());
    input
}

#[derive(Debug)]
pub struct Advice<'a> {
    next_ordinal: Cell<Option<u32>>,
    remaining: Cell<&'a [u8]>,
}

impl<'a> Advice<'a> {
    pub fn new(records: &'a [u8]) -> Self {
        Self {
            next_ordinal: Cell::new(Some(0)),
            remaining: Cell::new(records),
        }
    }

    /// Call on entry to each pairing method, including those it refuses.
    pub fn next(&self, op: Operation) -> Option<Witness> {
        let ordinal = self.next_ordinal.get()?;
        self.next_ordinal.set(ordinal.checked_add(1));
        let (witness, rest) = self.read(ordinal, op).unwrap_or((None, &[]));
        self.remaining.set(rest);
        witness
    }

    fn read(&self, ordinal: u32, op: Operation) -> Option<(Option<Witness>, &'a [u8])> {
        let remaining = self.remaining.get();
        let (record, rest) = remaining.split_first_chunk::<RECORD_LEN>()?;
        let tag = record[4];
        if record[5..8] != [0; 3] || !Operation::known(tag) {
            return None;
        }
        let witness_ordinal = u32::from_le_bytes(record[..4].try_into().unwrap());
        if witness_ordinal > ordinal {
            return Some((None, remaining));
        }
        if witness_ordinal < ordinal || tag != op as u8 {
            return None;
        }
        let witness = Witness::decode(op, record[8..].try_into().unwrap())?;
        Some((Some(witness), rest))
    }
}

pub struct Witness(WitnessValue);

enum WitnessValue {
    Bn254(BnWitness),
    Bls(BlsRoot),
    Kzg(BlsRoot),
}

impl Witness {
    pub fn decode(op: Operation, bytes: &[u8; PAYLOAD_LEN]) -> Option<Self> {
        Some(Self(match op {
            Operation::Bn254 => WitnessValue::Bn254(BnWitness::decode(bytes)?),
            Operation::Bls => WitnessValue::Bls(crate::kzg_fast::decode_root(bytes)?),
            Operation::Kzg => WitnessValue::Kzg(crate::kzg_fast::decode_root(bytes)?),
        }))
    }

    pub(crate) fn bn254(&self) -> Option<&BnWitness> {
        match &self.0 {
            WitnessValue::Bn254(witness) => Some(witness),
            _ => None,
        }
    }

    pub(crate) fn bls(&self) -> Option<&BlsRoot> {
        match &self.0 {
            WitnessValue::Bls(root) => Some(root),
            _ => None,
        }
    }

    pub(crate) fn kzg(&self) -> Option<&BlsRoot> {
        match &self.0 {
            WitnessValue::Kzg(root) => Some(root),
            _ => None,
        }
    }
}

/// Decode fixed-width little-endian field elements into aligned words.
pub(crate) fn decode_field<const N: usize>(bytes: &[u8], modulus: &[u64; N]) -> Option<[u64; N]> {
    if bytes.len() != 8 * N {
        return None;
    }
    let mut words = [0; N];
    for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(8)) {
        *word = u64::from_le_bytes(chunk.try_into().unwrap());
    }
    words.iter().rev().lt(modulus.iter().rev()).then_some(words)
}

#[cfg(test)]
mod tests {
    use super::decode_field;

    #[test]
    fn decode_field_requires_exact_width() {
        let modulus = [17];
        assert_eq!(decode_field(&[0; 7], &modulus), None);
        assert_eq!(decode_field(&[0; 9], &modulus), None);
        assert_eq!(decode_field(&1u64.to_le_bytes(), &modulus), Some([1]));
    }
}
