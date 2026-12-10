//! Built-in notebook macros. Secret values are a separate masked-input action,
//! never DSL operands, shell commands, cache keys, Debug output or receipts.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Mutex};
use zeroize::Zeroizing;
static AGENT_SLOTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
#[cfg(unix)]
struct ProcessGroup(u32);
#[cfg(unix)]
impl Drop for ProcessGroup {
    fn drop(&mut self) {
        unsafe {
            libc::kill(-(self.0 as i32), libc::SIGKILL);
        }
    }
}
#[derive(Debug, PartialEq, Eq, Serialize)]
pub enum Macro {
    Agent { provider: String, prompt: String },
    Secret { name: String },
}
fn name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}
pub fn parse(source: &str) -> Result<Option<Macro>> {
    let s = source.trim();
    if let Some(rest) = s
        .strip_prefix("/shh")
        .filter(|s| s.is_empty() || s.starts_with(char::is_whitespace))
    {
        let n = rest.trim();
        if !name(n) {
            return Err(Error::Invalid(
                "use /shh NAME, then the masked secret field; never include a value".into(),
            ));
        }
        return Ok(Some(Macro::Secret { name: n.into() }));
    }
    if let Some(rest) = s
        .strip_prefix("/agent")
        .filter(|s| s.is_empty() || s.starts_with(char::is_whitespace))
    {
        let rest = rest.trim();
        let (provider, prompt) = rest
            .split_once(char::is_whitespace)
            .ok_or_else(|| Error::Invalid("use /agent PROVIDER prompt".into()))?;
        if !name(provider) || prompt.trim().is_empty() || prompt.len() > 32768 {
            return Err(Error::Invalid("invalid agent request".into()));
        }
        return Ok(Some(Macro::Agent {
            provider: provider.into(),
            prompt: prompt.trim().into(),
        }));
    }
    Ok(None)
}
#[derive(Default)]
pub struct Vault {
    values: Mutex<BTreeMap<String, Zeroizing<String>>>,
}
impl Vault {
    pub fn put(&self, name_: &str, value: String) -> Result<()> {
        let value = Zeroizing::new(value);
        if !name(name_) || value.is_empty() || value.len() > 8192 || value.contains('\0') {
            return Err(Error::Invalid("invalid secret name or size".into()));
        }
        let mut values = self.values.lock().unwrap();
        if !values.contains_key(name_) && values.len() >= 32 {
            return Err(Error::Invalid("secret slots full".into()));
        }
        values.insert(name_.into(), value);
        Ok(())
    }
    pub fn redact(&self, text: &str) -> String {
        let values = self.values.lock().unwrap();
        let mut values: Vec<_> = values.values().collect();
        values.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let mut out = text.to_owned();
        for value in values {
            out = out.replace(value.as_str(), "[REDACTED]");
        }
        out
    }
    fn get(&self, name_: &str) -> Result<Zeroizing<String>> {
        self.values
            .lock()
            .unwrap()
            .get(name_)
            .cloned()
            .ok_or_else(|| Error::Denied("required secret is not configured; use /shh".into()))
    }
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Provider {
    /// Explicit executable + argv; never evaluated by a shell. Prompt goes on stdin.
    pub executable: String,
    pub args: Vec<String>,
    /// Child environment name -> vault reference. Config contains no secret values.
    #[serde(default)]
    pub secrets: BTreeMap<String, String>,
    /// Explicit non-secret process settings (e.g. HOME for an installed CLI).
    #[serde(default)]
    pub environment: BTreeMap<String, String>,
    pub model_digest: String,
    pub adapter_digest: String,
}
#[derive(Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub providers: BTreeMap<String, Provider>,
}
#[derive(Debug, Serialize)]
pub struct AgentOutput {
    pub text: String,
    pub provider: String,
    pub model_digest: String,
    pub adapter_digest: String,
    pub output_digest: String,
}
impl Config {
    pub fn validate(&self) -> Result<()> {
        if self.providers.len() > 16 {
            return Err(Error::Invalid("too many providers".into()));
        }
        for (n, p) in &self.providers {
            if !name(n)
                || !std::path::Path::new(&p.executable).is_absolute()
                || p.args.len() > 32
                || p.args.iter().any(|s| s.len() > 4096)
                || p.secrets.iter().any(|(k, v)| !name(k) || !name(v))
                || p.environment
                    .iter()
                    .any(|(k, v)| !name(k) || v.len() > 4096 || v.contains('\0'))
                || [&p.model_digest, &p.adapter_digest]
                    .iter()
                    .any(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                return Err(Error::Invalid("invalid provider configuration".into()));
            }
        }
        Ok(())
    }
    pub async fn run(
        &self,
        vault: &Vault,
        provider: &str,
        prompt: &str,
        cwd: &std::path::Path,
    ) -> Result<AgentOutput> {
        use sha2::{Digest, Sha256};
        use std::process::Stdio;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let _slot = AGENT_SLOTS
            .try_acquire()
            .map_err(|_| Error::Denied("agent capacity exhausted".into()))?;
        self.validate()?;
        let p = self
            .providers
            .get(provider)
            .ok_or_else(|| Error::Denied("provider is not configured".into()))?;
        // No inherited credentials; callers opt in to each vault binding.
        let mut command = tokio::process::Command::new(&p.executable);
        command
            .args(&p.args)
            .env_clear()
            .env("PATH", "/usr/local/bin:/usr/bin:/bin")
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        command.envs(&p.environment);
        for (k, n) in &p.secrets {
            command.env(k, vault.get(n)?.as_str());
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.as_std_mut().process_group(0);
        }
        let mut child = command
            .spawn()
            .map_err(|_| Error::Runtime("agent provider failed to start".into()))?;
        #[cfg(unix)]
        let _group = ProcessGroup(
            child
                .id()
                .ok_or_else(|| Error::Runtime("agent process unavailable".into()))?,
        );
        let mut input = child.stdin.take().unwrap();
        let out = child.stdout.take().unwrap();
        let err = child.stderr.take().unwrap();
        let run = async {
            let write = async move {
                input.write_all(prompt.as_bytes()).await?;
                input.shutdown().await?;
                drop(input);
                Ok::<_, std::io::Error>(())
            };
            let read = async {
                let mut bytes = Zeroizing::new(Vec::new());
                out.take(262145).read_to_end(&mut bytes).await?;
                if bytes.len() > 262144 {
                    return Err(std::io::Error::other("output limit"));
                }
                Ok::<_, std::io::Error>(bytes)
            };
            let drain = async {
                let mut bytes = Zeroizing::new(Vec::new());
                err.take(65537).read_to_end(&mut bytes).await?;
                if bytes.len() > 65536 {
                    return Err(std::io::Error::other("output limit"));
                }
                Ok::<_, std::io::Error>(bytes)
            };
            let (_, bytes, stderr) = tokio::try_join!(write, read, drain)
                .map_err(|_| Error::Runtime("agent I/O failed".into()))?;
            if bytes.len() > 262144 || stderr.len() > 65536 {
                return Err(Error::Runtime("agent output limit".into()));
            }
            let status = child
                .wait()
                .await
                .map_err(|_| Error::Runtime("agent wait failed".into()))?;
            if !status.success() {
                return Err(Error::Runtime("agent provider reported failure".into()));
            }
            // Redact before notebook events, persistence, API serialization or logging.
            let text = vault.redact(&String::from_utf8_lossy(&bytes));
            Ok(AgentOutput {
                text: text.clone(),
                provider: provider.into(),
                model_digest: p.model_digest.clone(),
                adapter_digest: p.adapter_digest.clone(),
                output_digest: format!("{:x}", Sha256::digest(text.as_bytes())),
            })
        };
        let result = tokio::time::timeout(std::time::Duration::from_secs(120), run).await;
        match result {
            Ok(Ok(v)) => Ok(v),
            other => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                match other {
                    Ok(Err(e)) => Err(e),
                    _ => Err(Error::Timeout),
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn secret_is_not_a_dsl_value() {
        assert!(parse("/shh KEY value-must-not-echo")
            .unwrap_err()
            .to_string()
            .find("value-must-not-echo")
            .is_none());
        assert_eq!(
            parse("/shh KEY").unwrap(),
            Some(Macro::Secret { name: "KEY".into() })
        );
        assert!(parse("/usr/bin/true").unwrap().is_none());
    }
    #[test]
    fn vault_redacts_overlaps() {
        let v = Vault::default();
        v.put("a", "secret".into()).unwrap();
        v.put("b", "secret-long".into()).unwrap();
        assert_eq!(v.redact("secret-long secret"), "[REDACTED] [REDACTED]");
    }
    #[tokio::test]
    async fn configured_provider_receives_stdin() {
        let p = Provider {
            executable: "/bin/cat".into(),
            args: vec![],
            secrets: BTreeMap::new(),
            environment: BTreeMap::new(),
            model_digest: "a".repeat(64),
            adapter_digest: "b".repeat(64),
        };
        let c = Config {
            providers: BTreeMap::from([("fixture".into(), p)]),
        };
        let v = Vault::default();
        v.put("key", "needle".into()).unwrap();
        let out = c
            .run(&v, "fixture", "echo needle", std::path::Path::new("/tmp"))
            .await
            .unwrap();
        assert_eq!(out.text, "echo [REDACTED]");
    }
}
