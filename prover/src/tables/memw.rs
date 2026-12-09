//! The walk's record of one memory or register access ([`MemwOperation`]).
//! The MEMW table it was named for is retired with the split memory format;
//! the walk still records register accesses this way before they become
//! register rows.

/// One memory or register access as the walk records it, its old values and
/// timestamps filled by the memory model: the source of a residual register
/// row ([`super::register_residual::RegRow`]).
#[derive(Debug, Clone)]
pub struct MemwOperation {
    /// Base address (64-bit)
    pub base_address: u64,
    /// Timestamp of this access
    pub timestamp: u64,
    /// Previous timestamps at the addresses (filled by memory model).
    pub old_timestamp: [u64; 8],
    /// Values to write. Each element is one memory byte (0-255) or, for register
    /// accesses, a 32-bit half of the register word — both fit in u32, so this is
    /// `[u32; 8]` rather than `[u64; 8]` to halve the struct's footprint (the walk
    /// materializes tens of millions of these; it is memory-bandwidth-bound).
    pub value: [u32; 8],
    /// Previous values at the addresses (filled by memory model). Same element
    /// domain as `value` (byte or 32-bit register half) → `[u32; 8]`.
    pub old: [u32; 8],
    /// Whether this is a register access (true) or memory access (false)
    pub is_register: bool,
    /// Access width: 1, 2, 4, or 8 bytes
    pub width: u8,
    /// Whether this is a read (true) or write (false)
    pub is_read: bool,
}

impl MemwOperation {
    /// Create a new MEMW operation.
    pub fn new(
        is_register: bool,
        base_address: u64,
        value: [u32; 8],
        timestamp: u64,
        width: u8,
        is_read: bool,
    ) -> Self {
        Self {
            is_register,
            base_address,
            value,
            timestamp,
            width,
            is_read,
            old: [0; 8],
            old_timestamp: [0; 8],
        }
    }

    /// Set the old values (from memory model).
    pub fn with_old(mut self, old: [u32; 8], old_timestamp: [u64; 8]) -> Self {
        self.old = old;
        self.old_timestamp = old_timestamp;
        self
    }

    /// Convert access width to the spec's flag representation (write2, write4, write8).
    ///
    /// | Width | write2 | write4 | write8 |
    /// |-------|--------|--------|--------|
    /// |   1   |   0    |   0    |   0    |
    /// |   2   |   1    |   0    |   0    |
    /// |   4   |   0    |   1    |   0    |
    /// |   8   |   0    |   0    |   1    |
    pub fn write_flags(&self) -> (bool, bool, bool) {
        match self.width {
            1 => (false, false, false),
            2 => (true, false, false),
            4 => (false, true, false),
            8 => (false, false, true),
            _ => (false, false, false),
        }
    }
}
