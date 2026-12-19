use std::ffi::OsStr;
use std::fmt;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use rustix::fd::OwnedFd;
use rustix::fs::{AtFlags, CWD, Dir, FileType, Mode, OFlags, ResolveFlags, openat2, statat};

/// A canonical source root and its eligible paths in relative path order.
#[derive(Debug)]
pub struct DiscoveredSource {
    /// The absolute, canonical directory supplied by the caller.
    pub root: PathBuf,
    /// UTF-8 paths relative to the root, sorted in byte order.
    pub relative_paths: Vec<String>,
}

/// A source scan that could not be completed.
#[derive(Debug)]
pub enum DiscoveryError {
    /// The root could not be resolved or an entry could not be inspected.
    Io { path: PathBuf, source: io::Error },
    /// An eligible file's relative path cannot be represented as UTF-8.
    NonUtf8Path(PathBuf),
}

impl fmt::Display for DiscoveryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(formatter, "cannot scan {path:?}: {source}"),
            Self::NonUtf8Path(path) => write!(formatter, "document path is not UTF-8: {path:?}"),
        }
    }
}

impl std::error::Error for DiscoveryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::NonUtf8Path(_) => None,
        }
    }
}

/// Discover regular `.md` and `.txt` files, skipping `.git` entries and child symlinks.
///
/// Requires Linux with `openat2` support.
///
/// # Errors
///
/// Returns an error if the root cannot be resolved, traversal fails, or an eligible path is not UTF-8.
pub fn discover_source(root: &Path) -> Result<DiscoveredSource, DiscoveryError> {
    scan_source(root).map(|(source, _)| source)
}

pub(crate) fn scan_source(root: &Path) -> Result<(DiscoveredSource, OwnedFd), DiscoveryError> {
    let root = root
        .canonicalize()
        .map_err(|source| DiscoveryError::Io {
            path: root.to_owned(),
            source,
        })?;
    let root_fd = open_source_root(&root).map_err(|source| DiscoveryError::Io {
        path: root.to_owned(),
        source,
    })?;
    let mut directories = vec![PathBuf::new()];
    let mut relative_paths = Vec::new();

    while let Some(relative_directory) = directories.pop() {
        let directory = root.join(&relative_directory);
        let entries = open_source_directory(&root_fd, &relative_directory).map_err(|source| {
            DiscoveryError::Io {
                path: directory.to_owned(),
                source,
            }
        })?;
        scan_directory(
            entries,
            &root,
            &relative_directory,
            &mut directories,
            &mut relative_paths,
        )?;
    }

    relative_paths.sort_unstable();
    Ok((
        DiscoveredSource {
            root,
            relative_paths,
        },
        root_fd,
    ))
}

pub(crate) fn open_source_root(root: &Path) -> io::Result<OwnedFd> {
    Ok(openat2(
        CWD,
        root,
        OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::NO_SYMLINKS,
    )?)
}

/// Resolve every component against the pinned root without following symlinks.
fn open_source_directory(root: &OwnedFd, relative: &Path) -> io::Result<Dir> {
    let path: &Path = if relative
        .as_os_str()
        .is_empty()
    {
        Path::new(".")
    } else {
        relative
    };
    let directory = openat2(
        root,
        path,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
    )?;

    Ok(Dir::new(directory)?)
}

fn scan_directory(
    mut entries: Dir,
    root: &Path,
    relative_directory: &Path,
    directories: &mut Vec<PathBuf>,
    relative_paths: &mut Vec<String>,
) -> Result<(), DiscoveryError> {
    while let Some(entry) = entries.read() {
        let entry = entry.map_err(|source| DiscoveryError::Io {
            path: root.join(relative_directory),
            source: source.into(),
        })?;
        let name = entry
            .file_name()
            .to_bytes();
        if matches!(name, b"." | b".." | b".git") {
            continue;
        }

        let relative_path = relative_directory.join(OsStr::from_bytes(name));
        let mut file_type = entry.file_type();
        if file_type == FileType::Unknown {
            let stat = entries
                .fd()
                .and_then(|directory| {
                    statat(directory, entry.file_name(), AtFlags::SYMLINK_NOFOLLOW)
                })
                .map_err(|source| DiscoveryError::Io {
                    path: root.join(&relative_path),
                    source: source.into(),
                })?;
            file_type = FileType::from_raw_mode(stat.st_mode);
        }

        if file_type == FileType::Directory {
            directories.push(relative_path);
        } else if file_type == FileType::RegularFile
            && matches!(
                relative_path
                    .extension()
                    .and_then(|extension| extension.to_str()),
                Some("md" | "txt")
            )
        {
            let path = relative_path
                .into_os_string()
                .into_string()
                .map_err(|path| DiscoveryError::NonUtf8Path(path.into()))?;
            relative_paths.push(path);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    #[test]
    fn rejects_a_directory_replaced_by_a_symlink() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let fixture = env::temp_dir().join(format!("hrr-discovery-{}-{nonce}", std::process::id()));
        let root = fixture.join("root");
        let outside = fixture.join("outside");
        fs::create_dir_all(root.join("chapter/examples")).unwrap();
        fs::create_dir_all(outside.join("examples")).unwrap();
        let root_fd = fs::File::open(&root)
            .unwrap()
            .into();
        let relative = Path::new("chapter/examples");
        open_source_directory(&root_fd, relative).unwrap();

        fs::rename(root.join("chapter"), root.join("old-chapter")).unwrap();
        symlink(&outside, root.join("chapter")).unwrap();

        let error = open_source_directory(&root_fd, relative).unwrap_err();
        fs::remove_dir_all(fixture).unwrap();
        assert_eq!(
            error.raw_os_error(),
            Some(rustix::io::Errno::LOOP.raw_os_error())
        );
    }
}
