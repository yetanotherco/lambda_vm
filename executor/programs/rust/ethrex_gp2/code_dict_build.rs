//! The code dictionary's named list and the check that builds the dictionary from it.
//!
//! Shared by this guest's build script (which embeds the dictionary) and by tooling/gp2-input (which leaves the listed codes out of the
//! witness it writes); it depends on nothing, the caller passes its Keccak-256.
//!
//! - `code_dict.list` (committed) names the dictionary: a header line, then one entry a
//!   line, `<keccak-256 of the code> <an address holding it>`, both hex. The order of the
//!   lines is the order of the codes in the program image.
//! - `code_dict.bin` (committed; tooling/gp2-code-dict/fetch-codes.py writes it from the list)
//!   holds the codes in list order, each as `length (u32 LE) || code`.
//!
//! [`build`] refuses any difference between the two: a code whose Keccak-256 is not its
//! line's hash, a missing or an extra code, a repeated hash, a malformed line. What it
//! returns is computed from the codes' own hashes, so a code is only ever found under the
//! Keccak-256 it has.

/// The list's first line: names the list format.
pub const LIST_HEADER: &str = "# lambda-vm/ethrex-gp2/code-dict/v1";
/// An index entry: `keccak256(code) || offset (u32 LE) || length (u32 LE)`.
pub const ENTRY: usize = 40;
/// Zero bytes after each code in the image: room for a reader that runs past a code's end,
/// as the witness's own codes have.
pub const PAD: usize = 40;
/// The largest dictionary this builds (codes and padding): it is program image the
/// verifier derives on every keyless verification.
pub const MAX_IMAGE: usize = 16 << 20;

/// One line of the list: the code's Keccak-256 and an address that holds it.
pub struct Entry {
    pub hash: [u8; 32],
    /// Where fetch-codes.py reads the code (`eth_getCode`); nothing here trusts it.
    #[allow(dead_code)]
    pub address: [u8; 20],
}

fn hex<const N: usize>(text: &str) -> Option<[u8; N]> {
    let text = text.strip_prefix("0x").unwrap_or(text);
    if text.len() != 2 * N || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; N];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

/// The list's entries, in order. Lines after the header that are empty or start with `#`
/// are comments.
pub fn parse_list(text: &str) -> Result<Vec<Entry>, String> {
    let mut lines = text.lines();
    if lines.next() != Some(LIST_HEADER) {
        return Err(format!("the list's first line is not `{LIST_HEADER}`"));
    }
    let mut entries = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for (number, line) in lines.enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        let (Some(hash), Some(address), 2) = (
            fields.first().and_then(|f| hex::<32>(f)),
            fields.get(1).and_then(|f| hex::<20>(f)),
            fields.len(),
        ) else {
            return Err(format!("list line {}: not `<hash> <address>`", number + 2));
        };
        if !seen.insert(hash) {
            return Err(format!("list line {}: a repeated hash", number + 2));
        }
        entries.push(Entry { hash, address });
    }
    if entries.is_empty() {
        return Err("the list names no code".into());
    }
    Ok(entries)
}

/// The codes of `code_dict.bin`, in order.
pub fn parse_codes(bin: &[u8]) -> Result<Vec<&[u8]>, String> {
    let mut codes = Vec::new();
    let mut rest = bin;
    while !rest.is_empty() {
        let (length, tail) = rest
            .split_first_chunk::<4>()
            .ok_or("code_dict.bin ends inside a length")?;
        let length = u32::from_le_bytes(*length) as usize;
        if length == 0 || length > tail.len() {
            return Err(format!(
                "code {}: length {length} out of range",
                codes.len()
            ));
        }
        let (code, tail) = tail.split_at(length);
        codes.push(code);
        rest = tail;
    }
    Ok(codes)
}

/// The dictionary as the program holds it: `(index, image)`. The image is the codes in list
/// order, each 8-aligned and followed by [`PAD`] zero bytes; the index has an [`ENTRY`] a
/// code, sorted by the hash's first eight bytes read as a little-endian word, then by the
/// whole hash. Refuses any code whose `keccak256` is not its line's hash and any count
/// mismatch.
pub fn build(
    list: &[Entry],
    codes: &[&[u8]],
    keccak256: &dyn Fn(&[u8]) -> [u8; 32],
) -> Result<(Vec<u8>, Vec<u8>), String> {
    if list.len() != codes.len() {
        return Err(format!(
            "the list names {} codes, code_dict.bin holds {}",
            list.len(),
            codes.len()
        ));
    }
    let mut image = Vec::new();
    let mut rows = Vec::with_capacity(list.len());
    for (number, (entry, code)) in list.iter().zip(codes).enumerate() {
        let hash = keccak256(code);
        if hash != entry.hash {
            return Err(format!(
                "code {number}: its keccak-256 is not the list's hash for it"
            ));
        }
        image.resize(image.len().next_multiple_of(8), 0);
        let offset = u32::try_from(image.len()).map_err(|_| "image too large")?;
        let length = u32::try_from(code.len()).map_err(|_| "code too large")?;
        rows.push((hash, offset, length));
        image.extend_from_slice(code);
        image.resize(image.len() + PAD, 0);
        if image.len() > MAX_IMAGE {
            return Err(format!("the dictionary is larger than {MAX_IMAGE} bytes"));
        }
    }
    rows.sort_by_key(|(hash, _, _)| (u64::from_le_bytes(hash[..8].try_into().unwrap()), *hash));
    let mut index = Vec::with_capacity(ENTRY * rows.len());
    for (hash, offset, length) in rows {
        index.extend_from_slice(&hash);
        index.extend_from_slice(&offset.to_le_bytes());
        index.extend_from_slice(&length.to_le_bytes());
    }
    Ok((index, image))
}
