use std::fs::{self, File, Metadata};
use std::io::{self, Read};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use rustix::fd::OwnedFd;
use rustix::fs::{Mode, OFlags, ResolveFlags, fstat, openat2};

use super::discovery::open_source_root;

use super::IngestError;

pub(super) fn prepare_data_dir(data_dir: &Path, root: &Path) -> Result<PathBuf, IngestError> {
    let absolute = std::path::absolute(data_dir)?;
    let mut ancestor = absolute.as_path();
    let mut missing = Vec::new();
    let mut resolved = loop {
        match ancestor.canonicalize() {
            Ok(existing) => break existing,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let Some((parent, name)) = ancestor
                    .parent()
                    .zip(ancestor.file_name())
                else {
                    return Err(error.into());
                };
                missing.push(name);
                ancestor = parent;
            }
            Err(error) => return Err(error.into()),
        }
    };
    resolved.extend(
        missing
            .into_iter()
            .rev(),
    );

    require_outside_source(&resolved, root)?;
    fs::create_dir_all(&resolved)?;
    let resolved = resolved.canonicalize()?;
    require_outside_source(&resolved, root)?;

    Ok(resolved)
}

fn require_outside_source(data_dir: &Path, root: &Path) -> Result<(), IngestError> {
    if data_dir.starts_with(root) {
        return Err(IngestError::InvalidInput(format!(
            "data directory {data_dir:?} must be outside source {root:?}"
        )));
    }

    Ok(())
}

/// Return None when the file's identity or contents changed during the read.
pub(super) fn read_document(
    root: &OwnedFd,
    path: &Path,
    max_bytes: u64,
) -> io::Result<Option<Vec<u8>>> {
    let mut file = File::from(open_document(
        root,
        path,
        OFlags::RDONLY | OFlags::NONBLOCK,
    )?);
    let before = file.metadata()?;
    if !before.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a regular file",
        ));
    }

    if before.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file exceeds SQLite's size limit",
        ));
    }
    let length = before.len() as usize;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(io::Error::other)?;
    bytes.resize(length, 0);
    let read = file.read_exact(&mut bytes);
    let extra = match file.read_exact(&mut [0]) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error),
    };
    let after = file.metadata()?;
    let current = open_document(root, path, OFlags::PATH)
        .and_then(|descriptor| File::from(descriptor).metadata());
    if !same_revision(&before, &after)
        || !current.is_ok_and(|metadata| same_revision(&after, &metadata))
    {
        return Ok(None);
    }

    read?;
    if extra? {
        return Ok(None);
    }
    std::str::from_utf8(&bytes)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;

    Ok(Some(bytes))
}

fn open_document(root: &OwnedFd, path: &Path, flags: OFlags) -> io::Result<OwnedFd> {
    Ok(openat2(
        root,
        path,
        flags | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
    )?)
}

fn same_revision(left: &Metadata, right: &Metadata) -> bool {
    left.dev() == right.dev()
        && left.ino() == right.ino()
        && left.len() == right.len()
        && (left.mtime(), left.mtime_nsec()) == (right.mtime(), right.mtime_nsec())
        && (left.ctime(), left.ctime_nsec()) == (right.ctime(), right.ctime_nsec())
}

/// Check that the canonical source path still names the directory we scanned.
pub(super) fn verify_root(root: &Path, pinned: &OwnedFd) -> Result<(), IngestError> {
    let before = fstat(pinned).map_err(io::Error::from)?;
    let current =
        open_source_root(root).and_then(|descriptor| fstat(descriptor).map_err(io::Error::from));
    if !current.is_ok_and(|stat| (stat.st_dev, stat.st_ino) == (before.st_dev, before.st_ino)) {
        return Err(IngestError::SourceChanged(root.to_owned()));
    }

    Ok(())
}
