//! Notebook options belong to the client daemon, even for an SSH/Docker workspace.
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::{ffi::OsString, path::PathBuf};

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NotebookConfig {
    pub enabled: bool,
    pub directory: Option<PathBuf>,
    pub retention_days: Option<u64>,
}

pub struct Resolved {
    pub enabled: bool,
    pub directory: Option<PathBuf>,
    pub retention_days: u64,
}

impl NotebookConfig {
    pub fn resolve(&self, env: impl Fn(&str) -> Option<OsString>) -> Result<Resolved> {
        let enabled = env("DK_IDE_NOTEBOOK")
            .map(|value| value == "1")
            .unwrap_or(self.enabled);
        // Preserve the rollback switch even when persistent settings are invalid.
        if !enabled {
            return Ok(Resolved {
                enabled,
                directory: None,
                retention_days: 30,
            });
        }
        let directory = env("DK_IDE_NOTEBOOK_DIR")
            .map(PathBuf::from)
            .or_else(|| self.directory.clone());
        let retention_days = env("DK_IDE_NOTEBOOK_RETENTION_DAYS")
            .map(|value| {
                value
                    .to_str()
                    .context("notebook retention must be UTF-8")?
                    .parse::<u64>()
                    .context("notebook retention must be an integer")
            })
            .transpose()?
            .or(self.retention_days)
            .unwrap_or(30);
        ensure!(
            (1..=3650).contains(&retention_days),
            "notebook retention must be 1–3650 days"
        );
        if let Some(path) = &directory {
            ensure!(
                path.is_absolute(),
                "notebook directory must be an absolute client-local path"
            );
        }
        Ok(Resolved {
            enabled,
            directory,
            retention_days,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_options_preserve_identity_and_legacy_defaults() {
        let original = include_str!("../container/ssh-workspace.json");
        let configured: crate::transport::Remote = serde_json::from_str(original).unwrap();
        let mut legacy: serde_json::Value = serde_json::from_str(original).unwrap();
        legacy.as_object_mut().unwrap().remove("notebook");
        let legacy: crate::transport::Remote = serde_json::from_value(legacy).unwrap();
        assert_eq!(
            serde_json::to_value(&configured).unwrap(),
            serde_json::to_value(&legacy).unwrap()
        );
        assert!(!legacy.notebook.resolve(|_| None).unwrap().enabled);
        assert!(
            legacy
                .notebook
                .resolve(|key| (key == "DK_IDE_NOTEBOOK").then(|| "1".into()))
                .unwrap()
                .enabled
        );
        let resolved = configured.notebook.resolve(|_| None).unwrap();
        assert!(resolved.enabled);
        assert!(resolved.directory.is_none());
        assert_eq!(resolved.retention_days, 30);
    }

    #[test]
    fn environment_overrides_each_workspace_option() {
        let config: NotebookConfig = serde_json::from_str(
            r#"{"enabled":true,"directory":"/private/history","retention_days":7}"#,
        )
        .unwrap();
        let resolved = config
            .resolve(|key| match key {
                "DK_IDE_NOTEBOOK_DIR" => Some("/override/history".into()),
                "DK_IDE_NOTEBOOK_RETENTION_DAYS" => Some("90".into()),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            resolved.directory.unwrap(),
            PathBuf::from("/override/history")
        );
        assert_eq!(resolved.retention_days, 90);
        let resolved = config.resolve(|_| None).unwrap();
        assert_eq!(
            resolved.directory.unwrap(),
            PathBuf::from("/private/history")
        );
        assert_eq!(resolved.retention_days, 7);
    }

    #[test]
    fn invalid_options_fail_but_rollback_still_works() {
        let mut config = NotebookConfig {
            enabled: true,
            directory: Some("relative".into()),
            retention_days: None,
        };
        assert!(config.resolve(|_| None).is_err());
        config.directory = None;
        for days in [0, 3651] {
            config.retention_days = Some(days);
            assert!(config.resolve(|_| None).is_err());
        }
        assert!(
            !config
                .resolve(|key| (key == "DK_IDE_NOTEBOOK").then(|| "0".into()))
                .unwrap()
                .enabled
        );
        assert!(serde_json::from_str::<NotebookConfig>(r#"{"enable":true}"#).is_err());
    }
}
