use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::time::Duration;

use rusqlite::{Connection, OpenFlags, OptionalExtension, params};

use super::IngestError;

const SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS sources (
        tenant_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        root BLOB NOT NULL,
        PRIMARY KEY (tenant_id, source_id)
    ) STRICT;
    CREATE TABLE IF NOT EXISTS documents (
        tenant_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        relative_path TEXT NOT NULL,
        revision BLOB NOT NULL CHECK (length(revision) = 32),
        original BLOB NOT NULL,
        PRIMARY KEY (tenant_id, source_id, relative_path),
        FOREIGN KEY (tenant_id, source_id) REFERENCES sources (tenant_id, source_id)
    ) STRICT;";

pub(super) enum Change {
    Added,
    Updated,
    Unchanged,
}

pub(super) fn open(data_dir: &Path) -> rusqlite::Result<Connection> {
    let connection = Connection::open_with_flags(
        data_dir.join("corpus.sqlite3"),
        OpenFlags::default() | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
    connection.busy_timeout(Duration::ZERO)?;
    connection.pragma_update(None, "foreign_keys", true)?;

    Ok(connection)
}

pub(super) fn bind_source(
    connection: &Connection,
    tenant: &str,
    source: &str,
    root: &Path,
) -> Result<(), IngestError> {
    connection.execute_batch(SCHEMA)?;
    let root_bytes = root
        .as_os_str()
        .as_bytes();
    let stored: Option<Vec<u8>> = connection
        .query_row(
            "SELECT root FROM sources WHERE tenant_id = ?1 AND source_id = ?2",
            params![tenant, source],
            |row| row.get(0),
        )
        .optional()?;

    match stored {
        Some(stored) if stored != root_bytes => Err(IngestError::InvalidInput(format!(
            "tenant {tenant:?}, source {source:?} is already bound to {:?}",
            Path::new(std::ffi::OsStr::from_bytes(&stored))
        ))),
        Some(_) => Ok(()),
        None => {
            connection.execute(
                "INSERT INTO sources (tenant_id, source_id, root) VALUES (?1, ?2, ?3)",
                params![tenant, source, root_bytes],
            )?;
            Ok(())
        }
    }
}

pub(super) fn save_document(
    connection: &Connection,
    tenant: &str,
    source: &str,
    relative_path: &str,
    bytes: &[u8],
) -> rusqlite::Result<Change> {
    let revision = blake3::hash(bytes);
    let previous: Option<Vec<u8>> = connection
        .query_row(
            "SELECT revision FROM documents
             WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3",
            params![tenant, source, relative_path],
            |row| row.get(0),
        )
        .optional()?;
    if previous.as_deref() == Some(revision.as_bytes()) {
        return Ok(Change::Unchanged);
    }

    connection.execute(
        "INSERT INTO documents (tenant_id, source_id, relative_path, revision, original)
         VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT (tenant_id, source_id, relative_path) DO UPDATE
         SET revision = excluded.revision, original = excluded.original",
        params![
            tenant,
            source,
            relative_path,
            revision
                .as_bytes()
                .as_slice(),
            bytes
        ],
    )?;
    Ok(if previous.is_some() {
        Change::Updated
    } else {
        Change::Added
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updates_preserve_the_other_tenants_document() {
        let mut connection = Connection::open_in_memory().unwrap();
        let transaction = connection
            .transaction()
            .unwrap();
        let root = Path::new("/book");
        for tenant in ["one", "two"] {
            bind_source(&transaction, tenant, "book", root).unwrap();
            let added = save_document(&transaction, tenant, "book", "intro.md", b"original");
            assert!(matches!(added, Ok(Change::Added)));
        }

        let unchanged = save_document(&transaction, "one", "book", "intro.md", b"original");
        let updated = save_document(&transaction, "one", "book", "intro.md", b"edited");
        assert!(matches!(unchanged, Ok(Change::Unchanged)));
        assert!(matches!(updated, Ok(Change::Updated)));
        transaction
            .commit()
            .unwrap();

        for (tenant, expected) in [("one", b"edited".as_slice()), ("two", b"original")] {
            let (original, revision): (Vec<u8>, Vec<u8>) = connection
                .query_row(
                    "SELECT original, revision FROM documents WHERE tenant_id = ?1",
                    [tenant],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap();
            assert_eq!(original, expected);
            assert_eq!(revision, blake3::hash(expected).as_bytes());
        }
    }
}
