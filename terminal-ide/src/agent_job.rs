//! Background provider harness; cancellation drops the existing core process-group guard.
use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
#[derive(Default)]
pub struct Job {
    state: Mutex<Value>,
    cancel: Mutex<Option<Arc<AtomicBool>>>,
}
impl Job {
    pub fn snapshot(&self) -> Value {
        self.state.lock().unwrap().clone()
    }
    pub fn cancel(&self) {
        if let Some(c) = self.cancel.lock().unwrap().as_ref() {
            c.store(true, Ordering::SeqCst);
        }
    }
    pub fn start(
        &self,
        app: Arc<crate::App>,
        provider: String,
        prompt: String,
        source: Option<String>,
    ) -> anyhow::Result<()> {
        let mut slot = self.cancel.lock().unwrap();
        anyhow::ensure!(
            slot.is_none(),
            "an agent task is already running; cancel it first"
        );
        let cancel = Arc::new(AtomicBool::new(false));
        *slot = Some(cancel.clone());
        *self.state.lock().unwrap() = json!({"status":"running","provider":provider,"step":"provider running; output is untrusted"});
        std::thread::spawn(move || {
            let result = (|| -> anyhow::Result<String> {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                runtime.block_on(async {
                    let run=app.agents.run(&app.secrets,&provider,&prompt,&app.workspace.root);
                    tokio::pin!(run);
                    loop {
                        tokio::select! {
                            result=&mut run => {let output=result?;return app.terminal.agent_annotation(output,source);},
                            _=tokio::time::sleep(std::time::Duration::from_millis(25))=>{anyhow::ensure!(!cancel.load(Ordering::SeqCst),"agent cancelled; child process group terminated");}
                        }
                    }
                })
            })();
            *app.agent_job.state.lock().unwrap() = match result {
                Ok(id) => {
                    json!({"status":"completed","cell_id":id,"step":"review proposal before applying or executing"})
                }
                Err(e) => json!({"status":"stopped","error":e.to_string()}),
            };
            app.agent_job.cancel.lock().unwrap().take();
        });
        Ok(())
    }
}
