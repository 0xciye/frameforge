use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("{0}")]
    Processing(String),

    #[error("Thiếu trường bắt buộc: {0}")]
    MissingField(String),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Sql(#[from] rusqlite::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),

    #[error(transparent)]
    Image(#[from] image::ImageError),
}

pub type EngineResult<T> = Result<T, EngineError>;

impl EngineError {
    pub fn msg(s: impl Into<String>) -> Self {
        Self::Processing(s.into())
    }
}
