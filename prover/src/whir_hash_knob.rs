//! Type dispatch for the block's pinned BLAKE3 WHIR base.

/// ★ Run `$body` with `$h` bound to the block's WHIR base configuration
/// ([`crate::hash_pin::BlockWhirHash`], the block proof family's hash) after
/// [`crate::block_whir::checked_base`] checks the format's base.
#[macro_export]
macro_rules! with_block_hash {
    ($base:expr, |$h:ident| $body:block) => {{
        $crate::block_whir::checked_base(&$base)?;
        #[allow(non_camel_case_types)]
        type $h = $crate::hash_pin::BlockWhirHash;
        $body
    }};
}

/// Bind the block's BLAKE3 hash for base proving or verification.
#[macro_export]
macro_rules! with_base_hash {
    ($base:expr, |$h:ident| $body:block) => {{ $crate::with_block_hash!($base, |$h| $body) }};
}
