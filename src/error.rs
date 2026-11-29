use std::io;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    File {
        path: String,
        #[source]
        source: io::Error,
    },
    #[error("{0} is not a valid model for this network")]
    InvalidModel(String),
    #[error("invalid SVG: {0}")]
    Svg(String),
    #[error("{path}: {reason}")]
    Png { path: String, reason: String },
    #[error("{path}: expected 150x50, got {width}x{height}")]
    Dimensions {
        path: String,
        width: u32,
        height: u32,
    },
    #[error("invalid answer '{0}'")]
    Label(String),
    #[error("line without a tab")]
    Line,
    #[error("{0}")]
    Argument(&'static str),
}

impl Error {
    pub fn file(path: &str, source: io::Error) -> Self {
        Error::File {
            path: path.to_string(),
            source,
        }
    }
}
