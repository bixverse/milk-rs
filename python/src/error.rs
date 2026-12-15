//! Mapping [`MilkErrors`] onto Python exceptions.

use milk_rs::prelude::MilkErrors;
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;

create_exception!(
    _milk,
    MilkError,
    PyException,
    "The Rust core ran but could not produce a result."
);

/// Carries a [`MilkErrors`] to the FFI boundary. Both it and `PyErr` are
/// foreign here, so the conversion needs a local type.
pub(crate) struct CoreErr(
    /// The error the library raised
    pub MilkErrors,
);

impl From<CoreErr> for PyErr {
    fn from(e: CoreErr) -> PyErr {
        let msg = e.0.to_string();
        match e.0 {
            MilkErrors::EmptyInput
            | MilkErrors::ShapeMismatch { .. }
            | MilkErrors::InvalidParam { .. }
            | MilkErrors::NonFinite
            | MilkErrors::DistanceNotSupported(_) => PyValueError::new_err(msg),
            MilkErrors::NoProgress { .. } | MilkErrors::LayoutFailed(_) => MilkError::new_err(msg),
        }
    }
}
