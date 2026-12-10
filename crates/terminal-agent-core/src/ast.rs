use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, num::NonZeroU64, path::PathBuf};
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Script(pub Vec<Statement>);
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Statement {
    SetEnv {
        name: String,
        value: String,
    },
    ChangeDir(PathBuf),
    Execute(Operation),
    Cache {
        ttl_seconds: NonZeroU64,
        operation: Operation,
    },
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Operation {
    Pipeline(Vec<Command>),
    ContextQuery {
        query: String,
    },
    ParseAst {
        path: PathBuf,
        language: String,
    },
    ReadFile {
        path: PathBuf,
    },
    WriteFile {
        path: PathBuf,
        contents: String,
    },
    /// Produces a proposed patch; applying it requires a separate authorized write.
    RefactorBlock {
        path: PathBuf,
        instruction: String,
    },
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Command {
    pub program: String,
    pub args: Vec<String>,
}
/// Ordered maps provide stable serialization for content-addressed keys.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Environment {
    pub cwd: PathBuf,
    pub variables: BTreeMap<String, String>,
    pub tenant: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Frame {
    Record(BTreeMap<String, serde_json::Value>),
    Text(String),
    Bytes(Vec<u8>),
    Diagnostic { message: String, is_error: bool },
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Output {
    Pipeline {
        frames: Vec<Frame>,
        exit_codes: Vec<i32>,
    },
    Context(Vec<ContextBlock>),
    Ast(serde_json::Value),
    File(String),
    Written,
    Patch(String),
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextBlock {
    pub path: PathBuf,
    pub content: String,
    pub revision: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceRequest {
    pub model: String,
    pub model_revision: String,
    pub instruction: String,
    pub context: Vec<ContextBlock>,
    pub parameters: BTreeMap<String, serde_json::Value>,
}
