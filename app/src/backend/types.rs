use serde::Deserialize;
use serde_json::Value;

use crate::state::project::ProjectState;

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
    ProjectLoaded {
        job_id: JobId,
        result: Result<Box<ProjectState>, String>,
    },
}

/// Counters of `import_images` with `dry_run`. Fields are required: a renamed counter must fail loudly.
#[derive(Debug, Clone, Deserialize)]
pub struct ImportDryRun {
    pub found_images: usize,
    pub new_images: usize,
    pub json_images: usize,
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
