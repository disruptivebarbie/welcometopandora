//! A single background rsync job; terminal input and lease renewal stay responsive.
use anyhow::{bail, Context, Result};
use serde::Serialize;
use std::{
    io::Read,
    os::unix::process::CommandExt,
    process::{Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[derive(Clone, Default, Serialize)]
pub struct Status {
    id: u64,
    running: bool,
    source: String,
    preview: bool,
    output: String,
    result: Option<String>,
    #[serde(skip)]
    cancelled: bool,
}
#[derive(Clone, Default)]
pub struct SyncJob(Arc<Mutex<Status>>);
impl SyncJob {
    pub fn running(&self) -> bool {
        self.0.lock().unwrap().running
    }
    pub fn snapshot(&self) -> Status {
        self.0.lock().unwrap().clone()
    }
    pub fn cancel(&self) {
        self.0.lock().unwrap().cancelled = true;
    }
    pub fn start(&self, mut command: Command, source: String, preview: bool) -> Result<()> {
        let mut state = self.0.lock().unwrap();
        if state.running {
            bail!("a sync is already running");
        }
        let mut child = command
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context(
                "start rsync; install rsync and OpenSSH on the IDE host and rsync on the SSH host",
            )?;
        *state = Status {
            id: state.id + 1,
            running: true,
            source,
            preview,
            ..Status::default()
        };
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let job = self.clone();
        std::thread::spawn(move || {
            let out = job.reader(stdout);
            let err = job.reader(stderr);
            let deadline = Instant::now() + Duration::from_secs(3600);
            let result = loop {
                if job.0.lock().unwrap().cancelled || Instant::now() >= deadline {
                    // Kill rsync and its SSH child so cancellation also closes output pipes.
                    unsafe {
                        libc::kill(-(child.id() as i32), libc::SIGKILL);
                    }
                    let _ = child.wait();
                    break "Cancelled or timed out; files already transferred remain on the remote host.".to_string();
                }
                match child.try_wait() {
                    Ok(Some(status)) => {
                        break if status.success() {
                            if preview {
                                "Preview complete. No files changed."
                            } else {
                                "Sync complete."
                            }
                            .into()
                        } else {
                            format!("rsync failed ({status}); some files may have transferred. See output.")
                        }
                    }
                    Ok(None) => std::thread::sleep(Duration::from_millis(100)),
                    Err(e) => {
                        // Kill rsync and its SSH child so cancellation also closes output pipes.
                        unsafe {
                            libc::kill(-(child.id() as i32), libc::SIGKILL);
                        }
                        let _ = child.wait();
                        break format!("rsync failed: {e}");
                    }
                }
            };
            let _ = out.join();
            let _ = err.join();
            let mut state = job.0.lock().unwrap();
            state.result = Some(result);
            state.running = false;
        });
        Ok(())
    }
    fn reader(&self, mut stream: impl Read + Send + 'static) -> std::thread::JoinHandle<()> {
        let job = self.clone();
        std::thread::spawn(move || {
            let mut buffer = [0; 4096];
            while let Ok(size) = stream.read(&mut buffer) {
                if size == 0 {
                    break;
                }
                let mut state = job.0.lock().unwrap();
                state
                    .output
                    .push_str(&String::from_utf8_lossy(&buffer[..size]));
                if state.output.len() > 32768 {
                    let mut start = state.output.len() - 32768;
                    while !state.output.is_char_boundary(start) {
                        start += 1;
                    }
                    state.output.drain(..start);
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn finished(job: &SyncJob) -> Status {
        let deadline = Instant::now() + Duration::from_secs(5);
        while job.running() {
            assert!(Instant::now() < deadline, "job did not finish");
            std::thread::sleep(Duration::from_millis(10));
        }
        job.snapshot()
    }
    #[test]
    fn reports_failure_and_bounds_output() {
        let job = SyncJob::default();
        let mut command = Command::new("/bin/sh");
        command.args([
            "-c",
            "head -c 70000 /dev/zero; echo diagnostic >&2; exit 23",
        ]);
        job.start(command, "/source".into(), false).unwrap();
        let status = finished(&job);
        assert!(status.result.unwrap().contains("23"));
        assert!(status.output.len() <= 32768);
        assert!(job
            .start(Command::new("/nonexistent/rsync"), "".into(), true)
            .is_err());
        assert!(!job.running());
    }
    #[test]
    fn cancellation_kills_children_and_allows_next_job() {
        let job = SyncJob::default();
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "sleep 30 & wait"]);
        job.start(command, "/source".into(), false).unwrap();
        assert!(job.start(Command::new("true"), "".into(), true).is_err());
        job.cancel();
        assert!(finished(&job).result.unwrap().contains("Cancelled"));
        job.start(Command::new("true"), "".into(), true).unwrap();
        assert!(finished(&job).result.unwrap().contains("Preview complete"));
    }
}
