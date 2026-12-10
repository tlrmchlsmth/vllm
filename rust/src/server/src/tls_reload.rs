// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Hot-reload of the TLS certificate material (`--enable-ssl-refresh`), mirroring
//! Python's `SSLCertRefresher`: when the cert/key/CA files change on disk, new
//! handshakes serve the new material without a restart.
//!
//! OpenSSL's [`SslContext`] is immutable once built, so a change rebuilds it and
//! swaps it into a [`ReloadableTls`] cell read per handshake; in-flight
//! connections keep the context they negotiated with.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use notify::{RecommendedWatcher, RecursiveMode, Watcher};
use openssl::ssl::SslContext;
use tls_listener::AsyncTls;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio_util::task::AbortOnDropHandle;
use tracing::{info, warn};

use crate::config::TlsConfig;
use crate::tls;

/// Event-grouping windows mirroring watchfiles' defaults: reload once `STEP`
/// passes with no new event, but never group longer than `DEBOUNCE` in total.
const STEP: Duration = Duration::from_millis(50);
const DEBOUNCE: Duration = Duration::from_millis(1600);

/// A swappable OpenSSL context: the acceptor reads the current context per
/// handshake, so a reloader can install a rebuilt one at runtime.
#[derive(Clone)]
pub(crate) struct ReloadableTls(Arc<ArcSwap<SslContext>>);

impl ReloadableTls {
    pub(crate) fn new(context: SslContext) -> Self {
        Self(Arc::new(ArcSwap::from_pointee(context)))
    }

    fn store(&self, context: SslContext) {
        self.0.store(Arc::new(context));
    }
}

/// Delegate to the crate's own `SslContext` acceptor. `accept` snapshots the
/// context into a fresh `Ssl` and returns an owned future, so the loaded handle
/// may drop.
impl<C> AsyncTls<C> for ReloadableTls
where
    C: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    type Stream = tokio_openssl::SslStream<C>;
    type Error = openssl::ssl::Error;
    type AcceptFuture = <SslContext as AsyncTls<C>>::AcceptFuture;

    fn accept(&self, conn: C) -> Self::AcceptFuture {
        self.0.load_full().accept(conn)
    }
}

/// Spawn the certificate watcher; dropping the returned handle (on shutdown)
/// aborts it.
pub(crate) fn spawn_cert_reloader(
    tls: TlsConfig,
    http: ReloadableTls,
    grpc: Option<ReloadableTls>,
) -> AbortOnDropHandle<()> {
    AbortOnDropHandle::new(tokio::spawn(run(tls, http, grpc)))
}

async fn run(tls: TlsConfig, http: ReloadableTls, grpc: Option<ReloadableTls>) {
    let files = watched_files(&tls);

    // Watch the parent directories: a symlink-swap rotation changes
    // the leaf inode, which a file watch would stop following.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let mut watcher = match notify::recommended_watcher(move |event| {
        let _ = tx.send(event);
    }) {
        Ok(watcher) => watcher,
        Err(err) => {
            warn!(error = %err, "failed to start the SSL certificate watcher; hot-reload disabled");
            return;
        }
    };
    let mut dirs = BTreeSet::new();
    update_watches(&mut watcher, &files, &mut dirs);
    if dirs.is_empty() {
        warn!("no SSL certificate directory could be watched; hot-reload is inactive");
        return;
    }
    info!(?files, "watching SSL certificate files for changes");

    // Any event triggers a whole-context rebuild, so we never inspect which file changed.
    while let Some(item) = rx.recv().await {
        log_watch_error(&item);
        // Coalesce the burst a rotation emits into one reload.
        let ceiling = tokio::time::sleep(DEBOUNCE);
        tokio::pin!(ceiling);
        loop {
            tokio::select! {
                _ = tokio::time::sleep(STEP) => break,
                _ = &mut ceiling => break,
                item = rx.recv() => match item {
                    Some(item) => log_watch_error(&item),
                    None => return,
                },
            }
        }
        update_watches(&mut watcher, &files, &mut dirs);
        reload(&tls, &http, grpc.as_ref());
    }
}

/// Log a watcher-reported error (e.g. inotify overflow) instead of dropping it.
/// The reload that follows re-reads the files, so an error is noted, not fatal.
fn log_watch_error(item: &notify::Result<notify::Event>) {
    if let Err(err) = item {
        warn!(error = %err, "SSL certificate watcher reported an error");
    }
}

/// Rebuild the active TLS context(s) and swap them in, all-or-nothing: if any
/// rebuild fails (a partial or malformed write), keep the current certificate
/// and log, never serving a half-updated pair.
pub(crate) fn reload(tls: &TlsConfig, http: &ReloadableTls, grpc: Option<&ReloadableTls>) {
    let http_context = match tls::build_server_config(tls) {
        Ok(context) => context,
        Err(err) => return keep_current(err),
    };
    let grpc_context = match grpc.map(|_| tls::build_grpc_server_config(tls)).transpose() {
        Ok(context) => context,
        Err(err) => return keep_current(err),
    };

    http.store(http_context);
    if let (Some(cell), Some(context)) = (grpc, grpc_context) {
        cell.store(context);
    }
    info!("Reloaded SSL certificate chain");
}

fn keep_current(err: anyhow::Error) {
    warn!(error = %err, "SSL certificate reload failed; keeping the current certificate");
}

/// The certificate files to watch: the cert chain (always), plus the key and CA
/// when configured separately.
fn watched_files(tls: &TlsConfig) -> Vec<PathBuf> {
    [
        tls.cert_file.as_deref(),
        tls.key_file.as_deref(),
        tls.ca_certs.as_deref(),
    ]
    .into_iter()
    .flatten()
    .map(PathBuf::from)
    .collect()
}

fn update_watches(
    watcher: &mut RecommendedWatcher,
    files: &[PathBuf],
    watching: &mut BTreeSet<PathBuf>,
) {
    let mut wanted = BTreeSet::new();
    for file in files {
        let Some(parent) = file.parent() else {
            continue;
        };
        // Follow rotating parent symlinks: watch the directory containing each
        // link before resolving the target, since a target watch pins its inode.
        let ancestors: Vec<_> = parent.ancestors().collect();
        for ancestor in ancestors.into_iter().rev() {
            if ancestor.symlink_metadata().is_ok_and(|metadata| metadata.is_symlink())
                && let Some(container) = ancestor.parent()
            {
                watch_directory(watcher, container, watching, &mut wanted);
            }
        }
        watch_directory(watcher, parent, watching, &mut wanted);
    }

    watching.retain(|dir| {
        if wanted.contains(dir) {
            true
        } else {
            let _ = watcher.unwatch(dir);
            false
        }
    });
}

fn watch_directory(
    watcher: &mut RecommendedWatcher,
    dir: &Path,
    watching: &mut BTreeSet<PathBuf>,
    wanted: &mut BTreeSet<PathBuf>,
) {
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let result = dir.canonicalize().map_err(notify::Error::io).and_then(|canonical| {
        if wanted.insert(canonical.clone()) && !watching.contains(&canonical) {
            watcher.watch(&canonical, RecursiveMode::NonRecursive)?;
            watching.insert(canonical);
        }
        Ok(())
    });
    if let Err(err) = result {
        warn!(error = %err, dir = %dir.display(), "failed to watch SSL certificate directory");
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::symlink;

    use super::*;

    #[test]
    fn watches_rotating_parent_symlink_and_updates_its_target() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path().canonicalize().unwrap();
        for version in ["v1", "v2"] {
            fs::create_dir(root.join(version)).unwrap();
        }
        symlink("v1", root.join("current")).unwrap();
        let files = [root.join("current/tls.crt"), root.join("current/tls.key")];
        let mut watcher =
            notify::recommended_watcher(|_: notify::Result<notify::Event>| {}).unwrap();
        let mut dirs = BTreeSet::new();

        update_watches(&mut watcher, &files, &mut dirs);
        assert_eq!(dirs, BTreeSet::from([root.clone(), root.join("v1")]));

        symlink("v2", root.join("staged")).unwrap();
        fs::rename(root.join("staged"), root.join("current")).unwrap();
        update_watches(&mut watcher, &files, &mut dirs);
        assert_eq!(dirs, BTreeSet::from([root.clone(), root.join("v2")]));
    }
}
