//! The EthProofs API v0 request bodies (`public/openapi.json` of
//! github.com/ethproofs/ethproofs): one per proof stage, and the cluster
//! registration body.

use base64::Engine;
use serde::Serialize;

/// A proof's stage, as the API names its three endpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The cluster will prove the block; proving has not started.
    Queued,
    /// Proving has started.
    Proving,
    /// The proof is done; the body carries it.
    Proved,
}

impl Stage {
    /// The endpoint's path under the API base URL.
    pub const fn path(self) -> &'static str {
        match self {
            Self::Queued => "/proofs/queued",
            Self::Proving => "/proofs/proving",
            Self::Proved => "/proofs/proved",
        }
    }
}

/// The body of `POST /proofs/queued` and `POST /proofs/proving`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BlockRef {
    pub block_number: u64,
    pub cluster_id: u64,
}

/// The body of `POST /proofs/proved`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Proved {
    pub block_number: u64,
    pub cluster_id: u64,
    /// Milliseconds to produce the proof, witness generation (the guest's
    /// execution) included, data fetching and submission excluded.
    pub proving_time: u64,
    /// Guest cycles; optional in the API.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proving_cycles: Option<u64>,
    /// The proof file's bytes, standard base64.
    pub proof: String,
    /// What a verifier must trust to check the proof ([`verifier_id`]).
    pub verifier_id: String,
}

impl Proved {
    /// The body for a finished proof. The API refuses a proving time of 0.
    pub fn new(
        block: BlockRef,
        proving_time_ms: u64,
        proving_cycles: Option<u64>,
        proof: &[u8],
        verifier_id: String,
    ) -> Result<Self, String> {
        if proving_time_ms == 0 {
            return Err("proving_time must be positive".into());
        }
        if proof.is_empty() {
            return Err("the proof is empty".into());
        }
        if proving_cycles == Some(0) {
            return Err("proving_cycles must be positive when given".into());
        }
        Ok(Self {
            block_number: block.block_number,
            cluster_id: block.cluster_id,
            proving_time: proving_time_ms,
            proving_cycles,
            proof: base64::engine::general_purpose::STANDARD.encode(proof),
            verifier_id,
        })
    }
}

/// The verifier identity sent as `verifier_id`: the BLAKE3 of the trusted
/// guest ELF's bytes and the proof's compression profile. A verifier of a
/// file needs exactly that ELF (it derives the recursion programs from it) and
/// accepts the file only under that profile.
pub fn verifier_id(elf: &[u8], compression: u8) -> String {
    format!(
        "lambda-vm:elf-blake3:{}:c{compression}",
        blake3::hash(elf).to_hex()
    )
}

/// How the cluster is deployed, as `POST /clusters` spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum DeploymentType {
    CloudHosted,
    OnPrem,
}

/// The body of `POST /clusters`. The server derives single- or multi-GPU
/// from `num_gpus`; the zkVM version must already exist on EthProofs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CreateCluster {
    pub name: String,
    pub zkvm_version_id: u64,
    pub num_gpus: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware_description: Option<String>,
    pub deployment_type: DeploymentType,
}

impl CreateCluster {
    /// Checks the limits the API's schema states (name ≤ 50 characters,
    /// hardware ≤ 200, positive ids and GPU count).
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() || self.name.chars().count() > 50 {
            return Err("the cluster name must have 1 to 50 characters".into());
        }
        if self.zkvm_version_id == 0 {
            return Err("zkvm_version_id must be positive".into());
        }
        if self.num_gpus == 0 {
            return Err("num_gpus must be positive".into());
        }
        if self
            .hardware_description
            .as_ref()
            .is_some_and(|h| h.chars().count() > 200)
        {
            return Err("the hardware description must have at most 200 characters".into());
        }
        Ok(())
    }
}
