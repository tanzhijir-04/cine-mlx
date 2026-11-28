use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Serialize)]
struct RpcRequest {
    jsonrpc: &'static str,
    id: u64,
    method: String,
    params: Value,
}

#[derive(Debug, Deserialize)]
struct RpcMessage {
    id: Option<u64>,
    method: Option<String>,
    params: Option<Value>,
    result: Option<Value>,
    error: Option<RpcError>,
}

#[derive(Debug, Deserialize)]
struct RpcError {
    code: i64,
    message: String,
}

pub struct MlxWorkerClient {
    child: Child,
    socket_path: PathBuf,
    stream: UnixStream,
    reader: BufReader<UnixStream>,
    next_id: u64,
}

impl MlxWorkerClient {
    pub fn spawn(engine_dir: &Path) -> Result<Self> {
        let pid = std::process::id();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let socket_path = std::env::temp_dir().join(format!("cine-upscale-{pid}-{ts}.sock"));
        if socket_path.exists() {
            let _ = std::fs::remove_file(&socket_path);
        }

        let mut child = Command::new("uv")
            .arg("--project")
            .arg(engine_dir)
            .args(["run", "--no-sync", "python", "-m", "mlx_engine.server", "--socket"])
            .arg(&socket_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| {
                format!(
                    "Failed to spawn Python MLX worker via uv in {}",
                    engine_dir.display()
                )
            })?;

        let deadline = Instant::now() + Duration::from_secs(30);
        let stream = loop {
            if let Some(status) = child.try_wait()? {
                bail!("Python MLX worker exited prematurely with status: {status}");
            }
            if socket_path.exists() {
                if let Ok(s) = UnixStream::connect(&socket_path) {
                    break s;
                }
            }
            if Instant::now() > deadline {
                let _ = child.kill();
                bail!("Timed out waiting for Python MLX worker socket at {}", socket_path.display());
            }
            std::thread::sleep(Duration::from_millis(80));
        };

        let reader_stream = stream.try_clone().context("Failed to clone UnixStream")?;
        let reader = BufReader::new(reader_stream);

        Ok(Self {
            child,
            socket_path,
            stream,
            reader,
            next_id: 1,
        })
    }

    pub fn call<F>(&mut self, method: &str, params: Value, mut on_notify: F) -> Result<Value>
    where
        F: FnMut(&str, &Value),
    {
        let id = self.next_id;
        self.next_id += 1;

        let req = RpcRequest {
            jsonrpc: "2.0",
            id,
            method: method.to_string(),
            params,
        };
        let mut line = serde_json::to_string(&req)?;
        line.push('\n');
        self.stream
            .write_all(line.as_bytes())
            .context("Failed to write RPC request to MLX worker")?;
        self.stream.flush()?;

        let mut buf = String::new();
        loop {
            buf.clear();
            let n = self
                .reader
                .read_line(&mut buf)
                .context("Failed to read RPC response from MLX worker")?;
            if n == 0 {
                bail!("MLX worker closed IPC socket unexpectedly");
            }
            let msg: RpcMessage = serde_json::from_str(buf.trim())
                .with_context(|| format!("Invalid JSON-RPC message from worker: {}", buf.trim()))?;

            if msg.id.is_none() {
                if let (Some(m), Some(p)) = (msg.method.as_deref(), msg.params.as_ref()) {
                    on_notify(m, p);
                }
                continue;
            }

            if msg.id == Some(id) {
                if let Some(err) = msg.error {
                    bail!("MLX worker RPC error ({}): {}", err.code, err.message);
                }
                return Ok(msg.result.unwrap_or(json!({})));
            }
        }
    }

    pub fn shutdown(&mut self) {
        let _ = self.call("shutdown", json!({}), |_, _| {});
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

impl Drop for MlxWorkerClient {
    fn drop(&mut self) {
        let _ = self.call("shutdown", json!({}), |_, _| {});
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.socket_path);
    }
}
