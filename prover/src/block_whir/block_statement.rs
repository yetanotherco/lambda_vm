//! The block statement: the fields a verifier reads before any root, owned
//! and borrowed, and the byte calls that absorb it.

use super::*;

/// Record the `append_bytes` calls [`absorb_block`] makes so the verifier and
/// workers can replay them. Their concatenation is [`block_statement_bytes`].
/// The replay requires a statement consisting only of byte strings.
pub(crate) fn block_statement_calls(
    statement: BlockStatement<'_>,
    tag: &[u8],
    elf_bytes: &[u8],
    config: &multilinear::whir_chain::ChainConfig,
    memory: crate::tables::fused_memory::MemoryFormat,
) -> Result<Vec<Vec<u8>>, String> {
    let mut calls = StatementCalls::default();
    absorb_block(
        &mut calls,
        tag,
        elf_bytes,
        statement.public_output,
        statement.table_counts,
        &fused_statement_words(
            memory,
            statement.fused_memory,
            statement.word_memory,
            statement.call_tables,
        ),
        statement.num_private_input_pages,
        statement.runtime_page_ranges,
        statement.table_num_vars,
        config,
        statement.groups,
    );
    if calls.foreign {
        return Err("the block statement absorbs more than byte strings".to_string());
    }
    Ok(calls.bytes)
}

/// A transcript that records `append_bytes` calls and nothing else
/// ([`block_statement_calls`]); any other call marks the record unusable.
#[derive(Default)]
struct StatementCalls {
    bytes: Vec<Vec<u8>>,
    foreign: bool,
}

impl IsTranscript<E> for StatementCalls {
    fn append_field_element(&mut self, _element: &FieldElement<E>) {
        self.foreign = true;
    }

    fn append_bytes(&mut self, new_bytes: &[u8]) {
        self.bytes.push(new_bytes.to_vec());
    }

    fn state(&self) -> [u8; 32] {
        [0; 32]
    }

    fn sample_field_element(&mut self) -> FieldElement<E> {
        self.foreign = true;
        FieldElement::zero()
    }

    fn sample_u64(&mut self, _upper_bound: u64) -> u64 {
        self.foreign = true;
        0
    }
}

/// The statement's fields: everything of a [`BlockWhirProof`] the verifier
/// reads before any root, which is everything but its argument.
#[derive(Clone, Copy, Debug)]
pub struct BlockStatement<'a> {
    pub table_num_vars: &'a [u8],
    pub runtime_page_ranges: &'a [RuntimePageRange],
    pub table_counts: &'a TableCounts,
    pub public_output: &'a [u8],
    pub num_private_input_pages: usize,
    pub groups: &'a [Vec<u32>],
    /// [`BlockWhirProof::fused_memory`].
    pub fused_memory: [u64; 2],
    /// [`BlockWhirProof::word_memory`].
    pub word_memory: [u64; 7],
    /// [`BlockWhirProof::call_tables`].
    pub call_tables: &'a [[u64; 2]],
}

/// A [`BlockStatement`] owned: what a statement observer keeps
/// ([`super::prove_block_whir_observed_groups`]).
#[derive(Clone, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct OwnedBlockStatement {
    pub table_num_vars: Vec<u8>,
    pub runtime_page_ranges: Vec<RuntimePageRange>,
    pub table_counts: TableCounts,
    pub public_output: Vec<u8>,
    pub num_private_input_pages: usize,
    pub groups: Vec<Vec<u32>>,
    pub fused_memory: [u64; 2],
    pub word_memory: [u64; 7],
    pub call_tables: Vec<[u64; 2]>,
}

impl OwnedBlockStatement {
    pub fn view(&self) -> BlockStatement<'_> {
        BlockStatement {
            table_num_vars: &self.table_num_vars,
            runtime_page_ranges: &self.runtime_page_ranges,
            table_counts: &self.table_counts,
            public_output: &self.public_output,
            num_private_input_pages: self.num_private_input_pages,
            groups: &self.groups,
            fused_memory: self.fused_memory,
            word_memory: self.word_memory,
            call_tables: &self.call_tables,
        }
    }
}

impl BlockStatement<'_> {
    pub fn to_owned(&self) -> OwnedBlockStatement {
        OwnedBlockStatement {
            table_num_vars: self.table_num_vars.to_vec(),
            runtime_page_ranges: self.runtime_page_ranges.to_vec(),
            table_counts: self.table_counts.clone(),
            public_output: self.public_output.to_vec(),
            num_private_input_pages: self.num_private_input_pages,
            groups: self.groups.to_vec(),
            fused_memory: self.fused_memory,
            word_memory: self.word_memory,
            call_tables: self.call_tables.to_vec(),
        }
    }
}

impl<L> BlockWhirProof<L> {
    /// The same proof carrying `local` for its local lookups.
    pub fn with_local<M>(self, local: M) -> BlockWhirProof<M> {
        BlockWhirProof {
            proof: self.proof,
            table_num_vars: self.table_num_vars,
            runtime_page_ranges: self.runtime_page_ranges,
            table_counts: self.table_counts,
            public_output: self.public_output,
            num_private_input_pages: self.num_private_input_pages,
            groups: self.groups,
            prepared: self.prepared,
            argues: self.argues,
            commit_ood: self.commit_ood,
            fused_memory: self.fused_memory,
            word_memory: self.word_memory,
            call_tables: self.call_tables,
            local,
        }
    }

    /// The proof's statement.
    pub fn statement(&self) -> BlockStatement<'_> {
        BlockStatement {
            table_num_vars: &self.table_num_vars,
            runtime_page_ranges: &self.runtime_page_ranges,
            table_counts: &self.table_counts,
            public_output: &self.public_output,
            num_private_input_pages: self.num_private_input_pages,
            groups: &self.groups,
            fused_memory: self.fused_memory,
            word_memory: self.word_memory,
            call_tables: &self.call_tables,
        }
    }
}
