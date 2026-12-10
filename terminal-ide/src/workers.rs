//! IDE-owned execution lanes. Numerical backends are configured executables;
//! an absent backend is unavailable, never a successful simulated computation.
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::HashMap,
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender, TrySendError},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, Eq, PartialEq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Lane {
    Qlora,
    L2,
    L1,
}
impl Lane {
    fn env(self) -> &'static str {
        match self {
            Self::Qlora => "DK_IDE_QLORA_WORKER",
            Self::L2 => "DK_IDE_L2_WORKER",
            Self::L1 => "DK_IDE_L1_WORKER",
        }
    }
    fn deadline(self) -> Duration {
        Duration::from_secs(match self {
            Self::Qlora => 600,
            Self::L2 => 120,
            Self::L1 => 5,
        })
    }
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub id: String,
    pub lane: Lane,
    /// Identity echoed by receipts; backend storage must enforce its own isolation.
    pub artifact: String,
    pub session: String,
    /// Post-GEOC latent history, explicitly batch/channel/time ordered.
    pub shape: [usize; 3],
    pub z: Vec<f32>,
}
impl Job {
    fn validate(&self) -> Result<()> {
        for s in [&self.id, &self.session] {
            if s.is_empty() || s.len() > 128 {
                bail!("job and session IDs must contain 1..128 bytes");
            }
        }
        if self.artifact.len() != 64 || !self.artifact.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("artifact must be a SHA-256 digest");
        }
        let size = self.shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d));
        if self.shape.contains(&0)
            || size != Some(self.z.len())
            || self.z.len() > 65536
            || self.z.iter().any(|v| !v.is_finite())
        {
            bail!("z must be finite [B,D,T], nonempty, at most 65536 elements");
        }
        Ok(())
    }
}
#[derive(Clone, Serialize)]
pub struct Status {
    pub lane: Lane,
    pub available: bool,
    pub state: String,
    pub submitted: u64,
    pub completed: u64,
    pub failed: u64,
    pub last_id: Option<String>,
    pub elapsed_ms: Option<u64>,
    pub error: Option<String>,
    pub result: Option<Value>,
}
struct Entry {
    sender: Option<SyncSender<Job>>,
    status: Arc<Mutex<Status>>,
}
pub struct Workers {
    entries: HashMap<Lane, Entry>,
    stop: Arc<AtomicBool>,
    joins: Mutex<Vec<thread::JoinHandle<()>>>,
}
impl Default for Workers {
    fn default() -> Self {
        Self::new(HashMap::new())
    }
}
impl Workers {
    pub fn from_env() -> Result<Self> {
        let mut commands = HashMap::new();
        for lane in [Lane::Qlora, Lane::L2, Lane::L1] {
            if let Some(value) = std::env::var_os(lane.env()) {
                let path = PathBuf::from(value);
                if !path.is_absolute() || !path.is_file() {
                    bail!("{} must name an absolute worker executable", lane.env());
                }
                commands.insert(lane, path);
            }
        }
        Ok(Self::new(commands))
    }
    fn new(commands: HashMap<Lane, PathBuf>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let mut entries = HashMap::new();
        let mut joins = Vec::new();
        for lane in [Lane::Qlora, Lane::L2, Lane::L1] {
            let command = commands.get(&lane).cloned();
            let status = Arc::new(Mutex::new(Status {
                lane,
                available: command.is_some(),
                state: if command.is_some() {
                    "idle"
                } else {
                    "unavailable"
                }
                .into(),
                submitted: 0,
                completed: 0,
                failed: 0,
                last_id: None,
                elapsed_ms: None,
                error: None,
                result: None,
            }));
            let sender = command.map(|command| {
                let (tx, rx) = mpsc::sync_channel::<Job>(2);
                let status = status.clone();
                let stop = stop.clone();
                joins.push(thread::spawn(move || {
                    while !stop.load(Ordering::Acquire) {
                        let job = match rx.recv_timeout(Duration::from_millis(50)) {
                            Ok(job) => job,
                            Err(mpsc::RecvTimeoutError::Timeout) => continue,
                            Err(_) => break,
                        };
                        {
                            let mut s = status.lock().unwrap();
                            s.state = "running".into();
                            s.last_id = Some(job.id.clone());
                            s.error = None;
                            s.result = None;
                        }
                        let start = Instant::now();
                        let output = run(&command, &job, &stop, lane.deadline());
                        let mut s = status.lock().unwrap();
                        s.elapsed_ms = Some(start.elapsed().as_millis() as u64);
                        match output {
                            Ok(result) => {
                                s.completed += 1;
                                s.state = "idle".into();
                                s.result = Some(result);
                            }
                            Err(e) => {
                                s.failed += 1;
                                s.state = "failed".into();
                                s.error = Some(format!("{e:#}"));
                            }
                        }
                    }
                    status.lock().unwrap().state = "stopped".into();
                }));
                tx
            });
            entries.insert(lane, Entry { sender, status });
        }
        Self {
            entries,
            stop,
            joins: Mutex::new(joins),
        }
    }
    pub fn submit(&self, job: Job) -> Result<()> {
        job.validate()?;
        if self.stop.load(Ordering::Acquire) {
            bail!("workers are stopping");
        }
        let entry = &self.entries[&job.lane];
        let tx = entry
            .sender
            .as_ref()
            .context("numerical backend is not configured")?;
        // Holding the status lock also orders acceptance before completion.
        let mut status = entry.status.lock().unwrap();
        match tx.try_send(job) {
            Ok(()) => {
                status.submitted += 1;
                Ok(())
            }
            Err(TrySendError::Full(_)) => bail!("worker queue full; job was not accepted"),
            Err(TrySendError::Disconnected(_)) => bail!("worker stopped; job was not accepted"),
        }
    }
    pub fn snapshot(&self) -> Vec<Status> {
        [Lane::Qlora, Lane::L2, Lane::L1]
            .iter()
            .map(|lane| self.entries[lane].status.lock().unwrap().clone())
            .collect()
    }
    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        for join in self.joins.lock().unwrap().drain(..) {
            let _ = join.join();
        }
    }
}
impl Drop for Workers {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn run(command: &PathBuf, job: &Job, stop: &AtomicBool, timeout: Duration) -> Result<Value> {
    use std::os::unix::process::CommandExt;
    let dir = tempfile::tempdir()?;
    let request = dir.path().join("request.json");
    let response = dir.path().join("response.json");
    std::fs::write(&request, serde_json::to_vec(job)?)?;
    // No shell, inherited terminal input, or unbounded stdout/stderr buffers.
    let mut child = Command::new(command)
        .arg("--request")
        .arg(&request)
        .arg("--response")
        .arg(&response)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn()
        .context("launch worker")?;
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if stop.load(Ordering::Acquire) || started.elapsed() >= timeout {
            // Backends may launch GPU helpers; terminate the entire job group.
            unsafe {
                libc::kill(-(child.id() as i32), libc::SIGKILL);
            }
            let _ = child.wait();
            bail!("worker cancelled or deadline exceeded");
        }
        thread::sleep(Duration::from_millis(10));
    };
    // Do not leave descendants behind after their owning executable exits.
    unsafe {
        libc::kill(-(child.id() as i32), libc::SIGKILL);
    }
    if !status.success() {
        bail!("worker exited with {status}");
    }
    use std::io::Read;
    if !std::fs::symlink_metadata(&response)
        .context("worker did not produce a receipt")?
        .file_type()
        .is_file()
    {
        bail!("worker receipt must be a regular file");
    }
    let mut bytes = Vec::new();
    std::fs::File::open(response)
        .context("worker did not produce a receipt")?
        .take(65537)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 65536 {
        bail!("worker receipt exceeds 64 KiB");
    }
    let value: Value = serde_json::from_slice(&bytes)?;
    if value["id"] != job.id
        || value["artifact"] != job.artifact
        || value["session"] != job.session
        || value["lane"] != serde_json::to_value(job.lane)?
        || value["status"] != "completed"
    {
        bail!("worker receipt identity/status mismatch");
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    fn job() -> Job {
        Job {
            id: "one".into(),
            lane: Lane::L2,
            artifact: "a".repeat(64),
            session: "session".into(),
            shape: [1, 2, 2],
            z: vec![0.; 4],
        }
    }
    fn script(text: &str) -> (tempfile::TempDir, PathBuf) {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("backend");
        std::fs::write(&p, text).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o700)).unwrap();
        (d, p)
    }
    #[test]
    fn refuses_invalid_tensor_and_unconfigured_backend() {
        let workers = Workers::default();
        assert!(workers
            .submit(job())
            .unwrap_err()
            .to_string()
            .contains("not configured"));
        let mut j = job();
        j.shape = [usize::MAX, 2, 2];
        assert!(j.validate().is_err());
        j = job();
        j.z[0] = f32::NAN;
        assert!(j.validate().is_err());
        assert!(workers
            .snapshot()
            .iter()
            .all(|s| !s.available && s.completed == 0));
    }
    #[test]
    fn deadline_kills_backend_and_missing_receipt_is_failure() {
        let (_dir, p) = script("#!/bin/sh\nsleep 10\n");
        let start = Instant::now();
        assert!(run(
            &p,
            &job(),
            &AtomicBool::new(false),
            Duration::from_millis(30)
        )
        .is_err());
        assert!(start.elapsed() < Duration::from_secs(2));
        let (_dir, p) = script("#!/bin/sh\nexit 0\n");
        assert!(run(&p, &job(), &AtomicBool::new(false), Duration::from_secs(1)).is_err());
    }
    #[test]
    fn slow_training_does_not_block_l2_and_queues_are_bounded() {
        let (_slow_dir, slow) = script("#!/bin/sh\nsleep 10\n");
        let receipt = serde_json::json!({"id":"one","artifact":"a".repeat(64),"session":"session","lane":"l2","status":"completed"});
        let (_fast_dir, fast) = script(&format!(
            "#!/bin/sh\ncat > \"$4\" <<'JSON'\n{receipt}\nJSON\n"
        ));
        let workers = Workers::new(HashMap::from([(Lane::Qlora, slow), (Lane::L2, fast)]));
        let mut train = job();
        train.lane = Lane::Qlora;
        workers.submit(train.clone()).unwrap();
        let start = Instant::now();
        while workers.snapshot()[0].state != "running" {
            assert!(start.elapsed() < Duration::from_secs(2));
            thread::sleep(Duration::from_millis(5));
        }
        workers.submit(train.clone()).unwrap();
        workers.submit(train.clone()).unwrap();
        assert!(workers
            .submit(train)
            .unwrap_err()
            .to_string()
            .contains("queue full"));
        workers.submit(job()).unwrap();
        while workers.snapshot()[1].completed == 0 {
            assert!(start.elapsed() < Duration::from_secs(2));
            thread::sleep(Duration::from_millis(5));
        }
        workers.shutdown();
        assert!(workers.submit(job()).is_err());
        assert!(workers.snapshot()[0].completed == 0);
    }
    #[test]
    fn receipt_must_match_identity() {
        let receipt = serde_json::json!({"id":"one","artifact":"a".repeat(64),"session":"session","lane":"l2","status":"completed"});
        let (_dir, p) = script(&format!(
            "#!/bin/sh\ncat > \"$4\" <<'JSON'\n{receipt}\nJSON\n"
        ));
        assert!(run(&p, &job(), &AtomicBool::new(false), Duration::from_secs(1)).is_ok());
        let mut wrong = job();
        wrong.session = "other".into();
        assert!(run(&p, &wrong, &AtomicBool::new(false), Duration::from_secs(1)).is_err());
    }
}
