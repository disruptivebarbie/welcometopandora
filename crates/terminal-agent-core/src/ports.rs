use crate::{ast::*, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::{num::NonZeroU64, time::Duration};
use tokio::sync::mpsc;

/// Bounded, backpressured channels between pipeline stages. Adapters define
/// codecs at process boundaries, drain stderr concurrently, and propagate exits.
pub type FrameSender = mpsc::Sender<Result<Frame>>;
pub type FrameReceiver = mpsc::Receiver<Result<Frame>>;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CacheKey(pub String);
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ticket(pub String);
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Lease {
    pub ticket: Ticket,
    pub worker: String,
    pub fence: NonZeroU64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceJob {
    pub tenant: String,
    pub key: CacheKey,
    pub request: InferenceRequest,
    pub ttl_seconds: NonZeroU64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimedJob {
    pub job: InferenceJob,
    pub lease: Lease,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum JobState {
    Pending,
    Complete(Output),
    Failed(String),
}

/// Redis implementation contract (no Redis connection is opened by this crate).
/// Namespace all keys by tenant and schema. Enqueue must atomically deduplicate
/// by key AND XADD a durable job, including when a previous ticket has expired.
/// Use Streams consumer groups, not lossy Pub/Sub as the source of truth.
/// Store serialized values with size limits and TTLs; bound queue admission.
#[async_trait]
pub trait AsyncCache: Send + Sync {
    async fn get(&self, key: &CacheKey) -> Result<Option<Output>>;
    async fn put(&self, key: &CacheKey, value: &Output, ttl: NonZeroU64) -> Result<()>;
    async fn enqueue(&self, job: InferenceJob) -> Result<Ticket>;
    /// Durable lookup, not a subscription. Failed/complete tickets must survive
    /// long enough for clients to reconnect and observe completion.
    async fn status(&self, ticket: &Ticket) -> Result<JobState>;
    /// Claim or reclaim an expired pending entry, incrementing its fence.
    async fn claim(&self, worker: &str, lease_for: Duration) -> Result<Option<ClaimedJob>>;
    async fn renew(&self, lease: &Lease, lease_for: Duration) -> Result<()>;
    /// Atomically validate the unexpired fence, publish result/cache or failure,
    /// and acknowledge the stream entry. Reject Pending and stale leases.
    /// At-least-once inference is expected; exactly-once model calls are not promised.
    async fn finish(&self, lease: &Lease, result: JobState) -> Result<()>;
}

/// Immutable preparation must capture every input used during execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prepared {
    pub operation: Operation,
    /// Content digest of source/dependencies, tool versions and adapter policy.
    pub fingerprint: String,
    /// Adapter asserts determinism and absence of externally visible mutations.
    pub cacheable: bool,
    pub inference: Option<InferenceRequest>,
}

#[async_trait]
pub trait Runtime: Send + Sync {
    /// Called before preparation, reads, queue submission or cache lookup.
    async fn authorize(&self, statement: &Statement, env: &Environment) -> Result<()>;
    /// Resolve/canonicalize directories and validate env names; never mutate the
    /// process-wide cwd/environment. Return state only after successful checks.
    async fn transition(&self, statement: &Statement, env: &Environment) -> Result<Environment>;
    /// Capture source/context for inference and an immutable execution snapshot.
    /// Refactors must supply model identity, revision and generation parameters.
    async fn prepare(&self, operation: &Operation, env: &Environment) -> Result<Prepared>;
    /// Execute against the prepared snapshot or reject changed inputs. Pipelines
    /// use bounded frame channels; enforce output limits while reading, kill and
    /// reap child processes on cancellation, and reject unsuccessful exit codes.
    async fn execute(&self, prepared: &Prepared, env: &Environment) -> Result<Output>;
}

#[async_trait]
pub trait ExecutionEngine: Send + Sync {
    async fn evaluate(&self, script: &Script, env: &mut Environment) -> Result<Vec<Output>>;
}
