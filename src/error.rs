use std::fmt;

/// Errors returned by MoreLFlow operators. Shape/dtype problems are reported
/// before any kernel launch; ROCm runtime failures carry the raw HIP status
/// code so callers can look it up with `hipGetErrorString`.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// Input/output slice lengths do not match the declared shape.
    ShapeMismatch { expected: usize, got: usize },
    /// A dimension that must be non-zero was zero.
    EmptyDimension { name: &'static str },
    /// eps must be finite and >= 0.
    InvalidEps(f32),
    /// HIP runtime call failed with this status code (hipError_t).
    Hip(i32),
    /// The ROCm backend was requested but this build has no `rocm` feature.
    RocmNotBuilt,
    /// An operator (or its backward / a device variant of it) is not
    /// implemented yet. Framework ops panic with this message rather than
    /// silently falling back to CPU; the payload names the missing piece.
    NotImplemented(String),
    /// A caller-supplied argument is invalid (bad name in a state dict,
    /// out-of-range hyperparameter, malformed serialized file, ...).
    InvalidArgument(String),
    /// Filesystem failure while saving/loading a state dict.
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch: expected {expected} elements, got {got}")
            }
            Error::EmptyDimension { name } => write!(f, "dimension {name} must be non-zero"),
            Error::InvalidEps(eps) => write!(f, "invalid eps: {eps}"),
            Error::Hip(code) => write!(f, "HIP runtime error (hipError_t = {code})"),
            Error::RocmNotBuilt => {
                write!(f, "ROCm backend not compiled in; rebuild with --features rocm")
            }
            Error::NotImplemented(what) => write!(f, "NotImplemented: {what}"),
            Error::InvalidArgument(what) => write!(f, "invalid argument: {what}"),
            Error::Io(what) => write!(f, "io error: {what}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn check_len(expected: usize, got: usize) -> Result<()> {
    if expected == got {
        Ok(())
    } else {
        Err(Error::ShapeMismatch { expected, got })
    }
}

pub(crate) fn check_eps(eps: f32) -> Result<()> {
    if eps.is_finite() && eps >= 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidEps(eps))
    }
}
