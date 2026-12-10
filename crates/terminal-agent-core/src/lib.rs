//! Typed terminal/agent DSL and asynchronous execution ports.
pub mod ast;
pub mod engine;
pub mod parser;
pub mod ports;
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("DSL parse error: {0}")]
    Parse(String),
    #[error("invalid operation: {0}")]
    Invalid(String),
    #[error("operation denied: {0}")]
    Denied(String),
    #[error("runtime failure: {0}")]
    Runtime(String),
    #[error("cache/queue failure: {0}")]
    Cache(String),
    #[error("execution deadline exceeded")]
    Timeout,
    #[error("serialization failed: {0}")]
    Serialization(#[from] serde_json::Error),
}
pub type Result<T> = std::result::Result<T, Error>;

pub mod macros;
