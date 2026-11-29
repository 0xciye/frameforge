use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JobId(pub u64);

#[derive(Debug)]
#[allow(dead_code)]
pub enum BackendEvent {
    Progress {
        job_id: JobId,
        command: String,
        payload: Value,
    },
    Finished {
        job_id: JobId,
        command: String,
        result: Result<Value, String>,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub runtime: String,
    pub engine_version: String,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct InferenceCapabilities {
    #[serde(default)]
    pub available: bool,
    #[serde(default)]
    pub onnxruntime_version: Option<String>,
    #[serde(default)]
    pub providers: Vec<String>,
    #[serde(default)]
    pub preferred_device: Option<String>,
    #[serde(default)]
    pub gpu_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineStatus {
    Checking,
    Ready {
        version: String,
        gpu_ready: bool,
        gpu_error: Option<String>,
    },
    Error(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct WorkerProgress {
    #[serde(default)]
    pub percent: Option<f64>,
    #[serde(default)]
    pub message: Option<String>,
}
