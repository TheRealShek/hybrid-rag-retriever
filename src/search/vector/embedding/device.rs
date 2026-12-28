use std::fs::{self, DirBuilder};
use std::os::unix::fs::DirBuilderExt;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use ort::environment::Environment;
use ort::session::Session;
use serde::Deserialize;
use tokenizers::Encoding;

use super::{EmbeddingError, run_embeddings};

/// Requested ONNX inference device.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EmbeddingDevice {
    /// Run inference on the CPU.
    #[default]
    Cpu,
    /// Require verified CUDA execution.
    Cuda,
    /// Try CUDA and use CPU when CUDA is unavailable or runs out of memory.
    Auto,
}

#[derive(Clone, Copy)]
pub(in crate::search) enum Placement {
    Cpu,
    Cuda,
    Mixed,
}

impl Placement {
    pub(in crate::search) fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Mixed => "cuda+cpu",
        }
    }
}

/// ONNX Runtime supports one environment per process. Keep it alive even when
/// a session fails to open or the last encoder is dropped.
pub(in crate::search) fn environment() -> Result<Environment, EmbeddingError> {
    static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);
    let mut cached = ENVIRONMENT
        .lock()
        .map_err(|_| ort::Error::new("ONNX Runtime environment lock was poisoned"))?;
    if let Some(environment) = cached.as_ref() {
        return Ok(environment.clone());
    }

    let runtime_path = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|path| !path.is_empty())
        .unwrap_or_else(|| "libonnxruntime.so".into());
    let environment = ort::init_from(runtime_path)?.build()?;
    *cached = Some(environment.clone());
    Ok(environment)
}

pub(super) fn cuda_session(
    environment: &Environment,
    model: &std::path::Path,
    warmup: &Encoding,
    provider: ort::ep::CUDA,
) -> Result<(Session, Placement), EmbeddingError> {
    profiled_session(
        environment,
        provider,
        |builder| builder.commit_from_file(model),
        |session| run_embeddings(session, std::slice::from_ref(warmup)).map(|_| ()),
    )
}

pub(in crate::search) fn profiled_session(
    environment: &Environment,
    provider: ort::ep::CUDA,
    load: impl FnOnce(&mut ort::session::builder::SessionBuilder) -> ort::Result<Session>,
    warmup: impl FnOnce(&mut Session) -> Result<(), EmbeddingError>,
) -> Result<(Session, Placement), EmbeddingError> {
    let builder = Session::builder(environment)?
        .with_no_environment_execution_providers()
        .map_err(ort::Error::from)?
        .with_execution_providers([provider
            .with_tf32(false)
            .build()
            .error_on_failure()])
        .map_err(|error| EmbeddingError::CudaUnavailable(error.to_string()))?;

    let profile = ProfileDirectory::create()?;
    let mut builder = builder
        .with_profiling(
            profile
                .0
                .join("warmup"),
        )
        .map_err(ort::Error::from)?;
    let mut session = load(&mut builder).map_err(cuda_startup_error)?;
    warmup(&mut session).map_err(|error| match error {
        EmbeddingError::Runtime(error) => cuda_startup_error(error),
        error => error,
    })?;
    let path = session.end_profiling()?;
    let trace = fs::read(path).map_err(EmbeddingError::ProfileIo)?;

    Ok((session, profile_placement(&trace)?))
}

pub(super) fn cpu_session(
    environment: &Environment,
    model: &std::path::Path,
) -> Result<Session, EmbeddingError> {
    Ok(Session::builder(environment)?
        .with_no_environment_execution_providers()
        .map_err(ort::Error::from)?
        .commit_from_file(model)?)
}

fn cuda_startup_error(error: ort::Error) -> EmbeddingError {
    if is_cuda_unavailable_message(error.message()) {
        return EmbeddingError::CudaUnavailable(error.to_string());
    }

    EmbeddingError::Runtime(error)
}

fn is_cuda_unavailable_message(message: &str) -> bool {
    is_cuda_out_of_memory_message(message)
        || message.contains("CUDA driver version is insufficient")
        || message.contains("no CUDA-capable device is detected")
        || message.contains("CUDNN_STATUS_NOT_INITIALIZED")
        || message.contains("CUBLAS_STATUS_NOT_INITIALIZED")
}

/// ORT surfaces CUDA allocation errors as runtime errors with backend-specific messages.
pub(in crate::search) fn cuda_out_of_memory(error: &ort::Error) -> bool {
    is_cuda_out_of_memory_message(error.message())
}

fn is_cuda_out_of_memory_message(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    message.contains("cudaerrormemoryallocation")
        || message.contains("cuda_error_out_of_memory")
        || message.contains("cuda failure 2:")
        || message.contains("cudnn_status_alloc_failed")
        || message.contains("cublas_status_alloc_failed")
        || message.contains("cufft_alloc_failed")
        || message.contains("cuda") && message.contains("out of memory")
        || message.contains("failed to allocate memory for requested buffer")
        || message.contains("bfcarena::allocaterawinternal")
            && message.contains("is smaller than requested bytes")
}

#[derive(Deserialize)]
struct ProfileEvent {
    #[serde(default)]
    cat: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    args: ProfileArgs,
}

#[derive(Default, Deserialize)]
struct ProfileArgs {
    provider: Option<String>,
}

/// Inspect executed kernels. Registration alone does not establish GPU execution.
fn profile_placement(trace: &[u8]) -> Result<Placement, EmbeddingError> {
    let events: Vec<ProfileEvent> =
        serde_json::from_slice(trace).map_err(EmbeddingError::ProfileFormat)?;
    let mut cuda = false;
    let mut cpu = false;
    for event in events {
        if event.cat == "Node"
            && event
                .name
                .ends_with("_kernel_time")
        {
            match event
                .args
                .provider
                .as_deref()
            {
                Some("CUDAExecutionProvider") => cuda = true,
                Some("CPUExecutionProvider") => cpu = true,
                _ => {}
            }
        }
    }

    if !cuda {
        return Err(EmbeddingError::CudaUnavailable(
            "the warm-up profile contains no CUDA kernels".to_owned(),
        ));
    }
    Ok(if cpu {
        Placement::Mixed
    } else {
        Placement::Cuda
    })
}

/// Own the ORT profile and its surrounding private directory, including on errors.
struct ProfileDirectory(PathBuf);

impl ProfileDirectory {
    fn create() -> Result<Self, EmbeddingError> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        loop {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("hrr-ort-{}-{id}", std::process::id()));
            match DirBuilder::new()
                .mode(0o700)
                .create(&path)
            {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(EmbeddingError::ProfileIo(error)),
            }
        }
    }
}

impl Drop for ProfileDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_cuda_kernel_and_detects_mixed_placement() {
        let meta = r#"{"args":{"name":"process_name"}}"#;
        let cpu = r#"{"cat":"Node","name":"shape_kernel_time","args":{"provider":"CPUExecutionProvider"}}"#;
        let cuda = r#"{"cat":"Node","name":"matmul_kernel_time","args":{"provider":"CUDAExecutionProvider"}}"#;
        assert!(matches!(
            profile_placement(format!("[{meta},{cpu}]").as_bytes()),
            Err(EmbeddingError::CudaUnavailable(_))
        ));
        assert!(matches!(
            profile_placement(format!("[{meta},{cuda}]").as_bytes()),
            Ok(Placement::Cuda)
        ));
        assert!(matches!(
            profile_placement(format!("[{meta},{cpu},{cuda}]").as_bytes()),
            Ok(Placement::Mixed)
        ));
    }

    #[test]
    fn classifies_cuda_oom_and_startup_errors() {
        let arena = "BFCArena::AllocateRawInternal Available memory of 5465600 is smaller than requested bytes of 12582912";
        let generic_oom = "CUDA failure 2: out of memory";
        let driver = "CUDA driver version is insufficient for CUDA runtime";
        let unrelated = "invalid tensor shape";

        assert!(is_cuda_out_of_memory_message(arena));
        assert!(is_cuda_out_of_memory_message(generic_oom));
        assert!(!is_cuda_out_of_memory_message(driver));
        assert!(!is_cuda_out_of_memory_message(unrelated));

        assert!(is_cuda_unavailable_message(arena));
        assert!(is_cuda_unavailable_message(driver));
        assert!(!is_cuda_unavailable_message(unrelated));
    }
}
