//! EthProofs client for lambda-vm: proves one Ethereum block with the `cli`
//! binary and builds the API's three stage bodies (queued, proving, proved).
//! By default nothing is sent: the bodies are printed. With a base URL and a
//! key the bodies are posted. See `README.md`.

pub mod affinity;
pub mod client;
pub mod fixed;
pub mod parse;
pub mod payload;
pub mod pipeline;
pub mod resident;
pub mod rpc;
