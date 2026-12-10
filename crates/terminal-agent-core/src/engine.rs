use crate::{ast::*, parser, ports::*, Error, Result};
use async_trait::async_trait;
use sha2::{Digest, Sha256};
use std::{num::NonZeroU64, time::Duration};

pub struct Engine<R, C> {
    pub runtime: R,
    pub cache: C,
    /// Total deadline per statement, including authorization and preparation.
    pub deadline: Duration,
    pub inference_ttl: NonZeroU64,
    pub max_output_bytes: usize,
}

/// Includes tenant, environment, immutable input snapshot, model and parameters.
/// Keep secrets out of Redis keys: only the digest is externally visible.
pub fn cache_key(prepared: &Prepared, env: &Environment) -> Result<CacheKey> {
    let bytes = serde_json::to_vec(&("terminal-agent/v1", env, prepared))?;
    Ok(CacheKey(format!(
        "terminal-agent:v1:{:x}",
        Sha256::digest(bytes)
    )))
}

impl<R: Runtime, C: AsyncCache> Engine<R, C> {
    async fn statement(
        &self,
        statement: &Statement,
        env: &mut Environment,
    ) -> Result<Option<Output>> {
        self.runtime.authorize(statement, env).await?;
        let (operation, explicit_ttl) = match statement {
            Statement::Execute(op) => (op, None),
            Statement::Cache {
                ttl_seconds,
                operation,
            } => (operation, Some(*ttl_seconds)),
            _ => {
                let next = self.runtime.transition(statement, env).await?;
                if next.tenant != env.tenant {
                    return Err(Error::Denied("tenant transition".into()));
                }
                *env = next;
                return Ok(None);
            }
        };
        if explicit_ttl.is_some() && matches!(operation, Operation::WriteFile { .. }) {
            return Err(Error::Invalid("file writes cannot be cached".into()));
        }
        if matches!(operation, Operation::Pipeline(commands) if commands.is_empty()) {
            return Err(Error::Invalid("empty pipeline".into()));
        }
        let prepared = self.runtime.prepare(operation, env).await?;
        if prepared.operation != *operation || prepared.fingerprint.is_empty() {
            return Err(Error::Invalid("invalid prepared operation/snapshot".into()));
        }
        let refactor = matches!(operation, Operation::RefactorBlock { .. });
        if refactor != prepared.inference.is_some() {
            return Err(Error::Invalid(
                "only refactors require inference requests".into(),
            ));
        }
        let ttl = explicit_ttl.or(if refactor {
            Some(self.inference_ttl)
        } else {
            None
        });
        if ttl.is_some() && !prepared.cacheable {
            return Err(Error::Invalid("operation is not safe to memoize".into()));
        }
        let key = cache_key(&prepared, env)?;
        if ttl.is_some() {
            if let Some(output) = self.cache.get(&key).await? {
                self.validate(operation, &output)?;
                return Ok(Some(output));
            }
        }
        let output = if let Some(request) = prepared.inference.clone() {
            let ticket = self
                .cache
                .enqueue(InferenceJob {
                    tenant: env.tenant.clone(),
                    key: key.clone(),
                    request,
                    ttl_seconds: ttl.unwrap_or(self.inference_ttl),
                })
                .await?;
            loop {
                match self.cache.status(&ticket).await? {
                    JobState::Pending => tokio::time::sleep(Duration::from_millis(100)).await,
                    JobState::Complete(output) => break output,
                    JobState::Failed(message) => return Err(Error::Runtime(message)),
                }
            }
        } else {
            self.runtime.execute(&prepared, env).await?
        };
        self.validate(operation, &output)?;
        // Inference workers atomically publish their result using a fenced lease.
        if !refactor {
            if let Some(ttl) = ttl {
                self.cache.put(&key, &output, ttl).await?;
            }
        }
        Ok(Some(output))
    }
    fn validate(&self, operation: &Operation, output: &Output) -> Result<()> {
        let compatible = matches!(
            (operation, output),
            (Operation::ContextQuery { .. }, Output::Context(_))
                | (Operation::ParseAst { .. }, Output::Ast(_))
                | (Operation::ReadFile { .. }, Output::File(_))
                | (Operation::WriteFile { .. }, Output::Written)
                | (Operation::RefactorBlock { .. }, Output::Patch(_))
        ) || matches!((operation, output),
                (Operation::Pipeline(commands), Output::Pipeline { exit_codes, .. })
                if exit_codes.len() == commands.len() && exit_codes.iter().all(|code| *code == 0));
        if !compatible {
            return Err(Error::Invalid(
                "incorrect output type or unsuccessful pipeline".into(),
            ));
        }
        if serde_json::to_vec(output)?.len() > self.max_output_bytes {
            return Err(Error::Invalid("output exceeds configured limit".into()));
        }
        Ok(())
    }
}
#[async_trait]
impl<R: Runtime, C: AsyncCache> ExecutionEngine for Engine<R, C> {
    async fn evaluate(&self, script: &Script, env: &mut Environment) -> Result<Vec<Output>> {
        let mut outputs = Vec::new();
        let mut total_bytes = 0usize;
        for statement in &script.0 {
            if let Some(output) =
                tokio::time::timeout(self.deadline, self.statement(statement, env))
                    .await
                    .map_err(|_| Error::Timeout)??
            {
                total_bytes = total_bytes.saturating_add(serde_json::to_vec(&output)?.len());
                if total_bytes > self.max_output_bytes {
                    return Err(Error::Invalid(
                        "script output exceeds configured limit".into(),
                    ));
                }
                outputs.push(output);
            }
        }
        Ok(outputs)
    }
}
/// Parse completely before any side effects, then evaluate sequentially.
pub async fn evaluate_script(
    engine: &dyn ExecutionEngine,
    source: &str,
    env: &mut Environment,
) -> Result<Vec<Output>> {
    engine.evaluate(&parser::parse(source)?, env).await
}
