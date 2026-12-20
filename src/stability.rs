//! Long-run stability layer: the machinery that keeps a multi-hour
//! training run alive — or, when it cannot, loses as few steps as
//! possible and says so loudly.
//!
//! Why this module exists: on 2026-12-16 night a 0.3B run filled its
//! 25 GB volume, the checkpoint save crashed training, and ~77 steps
//! of scarce GPU time were lost. The rules that came out of that
//! night, and that this module enforces, are:
//!
//! 1. **A checkpoint save must never crash training.** Disk space is
//!    checked *before* writing; old checkpoints are pruned first if
//!    that makes room; if it still does not fit, the save is skipped
//!    with an alert and training continues. IO failures retry a
//!    bounded number of times, then skip. The previous checkpoint
//!    stays intact throughout (atomic tmp + fsync + rename + fsync
//!    of the directory).
//! 2. **Non-finite loss/gradients skip the update, count, and —
//!    after a configurable run of consecutive failures — roll back
//!    to the last good checkpoint** instead of burning GPU hours on
//!    a diverged state. Grad-norm spikes are recorded even when the
//!    step proceeds (clipping bounds the damage; the record is for
//!    post-mortems).
//! 3. **Slow leaks are watched, not discovered at OOM.** Host RSS
//!    (`/proc/self/status`), open file descriptors
//!    (`/proc/self/fd`), and the ROCm caching allocator's live /
//!    cached bytes are sampled periodically and compared against a
//!    baseline with configurable growth thresholds.
//! 4. **The process is observable and stoppable.** An atomically
//!    updated heartbeat file (step / loss / tok/s / timestamp) feeds
//!    `scripts/watchdog.py`; SIGTERM/SIGINT set a flag the trainer
//!    checks between steps, saving a checkpoint before exiting
//!    instead of dying mid-write.
//!
//! Alerts go through a callback ([`AlertSink`]) so the crate's log
//! module can be wired in at integration time; the default sink
//! prints to stderr. Nothing here allocates in the training hot
//! path: sampling happens on log/checkpoint cadence, not per
//! micro-batch.
//!
//! Zero dependencies, like the rest of the crate: available disk
//! space and signal handling use hand-declared libc FFI on Linux,
//! with documented degradation elsewhere (see
//! [`available_space_bytes`] and [`install_shutdown_handlers`]).

use std::collections::VecDeque;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------
// Alerts (callback interface; log-module integration point)
// ---------------------------------------------------------------------

/// Severity of a [`StabilityAlert`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlertLevel {
    Info,
    Warning,
    Error,
}

impl AlertLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            AlertLevel::Info => "info",
            AlertLevel::Warning => "warn",
            AlertLevel::Error => "error",
        }
    }
}

/// One stability event: a skipped checkpoint, a non-finite step, a
/// rollback, a resource-growth warning, a shutdown save, ...
///
/// `kind` is a stable machine-readable tag (`"checkpoint_skipped"`,
/// `"nonfinite_step"`, `"rollback"`, `"rss_growth"`, ...); `message`
/// is the human-readable detail with the numbers in it.
#[derive(Clone, Debug)]
pub struct StabilityAlert {
    pub level: AlertLevel,
    pub kind: &'static str,
    /// Trainer step the alert belongs to, when known.
    pub step: Option<usize>,
    pub message: String,
}

impl StabilityAlert {
    pub fn new(
        level: AlertLevel,
        kind: &'static str,
        step: Option<usize>,
        message: String,
    ) -> StabilityAlert {
        StabilityAlert {
            level,
            kind,
            step,
            message,
        }
    }
}

impl std::fmt::Display for StabilityAlert {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.step {
            Some(step) => write!(
                f,
                "[stability][{}] {} step={step}: {}",
                self.level.as_str(),
                self.kind,
                self.message
            ),
            None => write!(
                f,
                "[stability][{}] {}: {}",
                self.level.as_str(),
                self.kind,
                self.message
            ),
        }
    }
}

/// Callback receiving every stability alert. The trainer's default
/// sink prints alerts to stderr; install a custom sink (e.g. wired
/// to the crate log module, or a counter in tests/soak runs) via
/// `Trainer::set_alert_sink`.
pub type AlertSink = Box<dyn FnMut(&StabilityAlert)>;

/// The default sink: one line per alert on stderr.
pub fn stderr_alert_sink() -> AlertSink {
    Box::new(|alert: &StabilityAlert| eprintln!("{alert}"))
}

// ---------------------------------------------------------------------
// Checkpoint policy: disk preflight, rotation, atomic write
// ---------------------------------------------------------------------

/// What to do when available disk space cannot be determined
/// (non-Linux platform, statvfs failure, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnknownSpacePolicy {
    /// Write anyway, with a warning alert. The atomic-write
    /// machinery still protects the previous checkpoint if the
    /// write runs out of space mid-way; the cost is a wasted
    /// partial write. This is the default: an unknown answer must
    /// not silently disable checkpointing for a whole run.
    ProceedWithWarning,
    /// Skip the save. For volumes where a partial 3.5 GB write is
    /// itself dangerous (shared quota, other tenants).
    Skip,
}

/// Checkpoint saving policy: how many checkpoints to keep, how much
/// free space to demand, and how hard to retry.
///
/// Disk math (see `docs/STABILITY.md` for the full budget): one
/// checkpoint of the default 290.7M-param model is ~3.5 GB
/// (weights + AdamW m + v, all f32). During a save, the new file is
/// written to a tmp sibling while the retained checkpoints still
/// exist, so the volume must hold `(keep_last + 1)` checkpoints at
/// peak, plus [`safety_margin_bytes`](CheckpointPolicy::safety_margin_bytes),
/// plus data/logs/everything else. The preflight check itself only
/// demands `new_checkpoint_bytes + safety_margin` of *free* space,
/// because the retained checkpoints are already counted in used
/// space.
#[derive(Clone, Debug)]
pub struct CheckpointPolicy {
    /// Total checkpoints retained after a successful save,
    /// including the latest at the target path; the rest are
    /// `<name>.bak-<step>` siblings. Default 2 (latest + one
    /// fallback). Must be >= 1. On a 25 GB volume with a 3.5 GB
    /// checkpoint, 2 keeps peak checkpoint footprint at ~10.5 GB.
    pub keep_last: usize,
    /// Free space that must remain *after* the new checkpoint is
    /// written. Default 1 GiB — room for logs, the heartbeat, and
    /// the next thing that wants disk at 3 a.m. The effective
    /// margin is capped at one checkpoint size
    /// ([`effective_safety_margin`]), so a tiny model's checkpoint
    /// is not held to a full-size model's margin.
    pub safety_margin_bytes: u64,
    /// Total write attempts (1 = no retry) before giving up and
    /// skipping the save. Default 3. A disk-full error (ENOSPC)
    /// never retries: it will not fix itself in 250 ms.
    pub max_attempts: usize,
    /// Base backoff between attempts, multiplied by attempt number.
    /// Default 250 ms.
    pub retry_backoff_ms: u64,
    /// Prune oldest backups before writing when free space is
    /// short (down to keeping only the current latest, which is
    /// never deleted before its replacement is safely renamed).
    /// Default true.
    pub prune_before_write_if_needed: bool,
    pub unknown_space: UnknownSpacePolicy,
    /// Override the measured free space. For fault-injection tests
    /// and for operators who know their quota better than statvfs
    /// does (e.g. a container quota statvfs cannot see). `None`
    /// (default) measures the real volume.
    pub free_space_override: Option<u64>,
}

impl Default for CheckpointPolicy {
    fn default() -> Self {
        CheckpointPolicy {
            keep_last: 2,
            safety_margin_bytes: 1 << 30,
            max_attempts: 3,
            retry_backoff_ms: 250,
            prune_before_write_if_needed: true,
            unknown_space: UnknownSpacePolicy::ProceedWithWarning,
            free_space_override: None,
        }
    }
}

impl CheckpointPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.keep_last == 0 {
            return Err("CheckpointPolicy.keep_last must be >= 1".into());
        }
        if self.max_attempts == 0 {
            return Err("CheckpointPolicy.max_attempts must be >= 1".into());
        }
        Ok(())
    }
}

/// Safety margin actually demanded for a checkpoint of
/// `ckpt_bytes`: the configured margin, capped at one checkpoint
/// size (a 1 GiB margin makes sense next to a 3.5 GB checkpoint,
/// not next to a 200 KB tiny-model one).
pub fn effective_safety_margin(ckpt_bytes: u64, policy: &CheckpointPolicy) -> u64 {
    policy.safety_margin_bytes.min(ckpt_bytes)
}

/// Peak checkpoint footprint on the volume for a checkpoint of
/// `ckpt_bytes` under this policy: retained checkpoints plus the
/// tmp file being written, plus the safety margin. Budget the
/// volume for at least this much *checkpoint* space, on top of
/// data and logs.
pub fn checkpoint_disk_budget_bytes(ckpt_bytes: u64, policy: &CheckpointPolicy) -> u64 {
    (policy.keep_last as u64 + 1)
        .saturating_mul(ckpt_bytes)
        .saturating_add(effective_safety_margin(ckpt_bytes, policy))
}

/// Outcome of the pre-write disk check. Pure function of its
/// inputs ([`preflight_checkpoint`]) so fault injection is just
/// "pass a fake free-space number".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreflightDecision {
    /// Enough free space; write now.
    Proceed,
    /// Free space unknown; policy says write anyway (alert).
    ProceedUnknownSpace,
    /// Short on space, but pruning the `backups_to_prune` oldest
    /// backups (freeing `prune_bytes`) makes room. The current
    /// latest checkpoint is never pruned before its replacement
    /// exists.
    PruneThenProceed {
        backups_to_prune: usize,
        prune_bytes: u64,
    },
    /// Cannot fit even after pruning every backup. Skip the save,
    /// alert, keep training; `shortfall_bytes` is how much more
    /// free space would have been needed.
    SkipInsufficient { shortfall_bytes: u64 },
    /// Free space unknown; policy says skip.
    SkipUnknownSpace,
}

#[derive(Clone, Copy, Debug)]
pub struct Preflight {
    pub free_bytes: Option<u64>,
    /// Free space demanded: `new_bytes + safety_margin`.
    pub required_free_bytes: u64,
    pub decision: PreflightDecision,
}

/// Decide whether a checkpoint of `new_bytes` may be written.
///
/// `backup_bytes_oldest_first` is the size of each existing backup
/// checkpoint, oldest first (see [`list_checkpoint_backups`]).
pub fn preflight_checkpoint(
    free_bytes: Option<u64>,
    new_bytes: u64,
    policy: &CheckpointPolicy,
    backup_bytes_oldest_first: &[u64],
) -> Preflight {
    let required = new_bytes.saturating_add(effective_safety_margin(new_bytes, policy));
    let decision = match free_bytes {
        None => match policy.unknown_space {
            UnknownSpacePolicy::ProceedWithWarning => PreflightDecision::ProceedUnknownSpace,
            UnknownSpacePolicy::Skip => PreflightDecision::SkipUnknownSpace,
        },
        Some(free) if free >= required => PreflightDecision::Proceed,
        Some(free) => {
            // Shortfall after pruning everything prunable.
            let prunable: u64 = if policy.prune_before_write_if_needed {
                backup_bytes_oldest_first
                    .iter()
                    .fold(0u64, |acc, &b| acc.saturating_add(b))
            } else {
                0
            };
            let mut decision = PreflightDecision::SkipInsufficient {
                shortfall_bytes: required
                    .saturating_sub(free)
                    .saturating_sub(prunable),
            };
            if policy.prune_before_write_if_needed {
                let mut freed = 0u64;
                for (i, &bytes) in backup_bytes_oldest_first.iter().enumerate() {
                    freed = freed.saturating_add(bytes);
                    if free.saturating_add(freed) >= required {
                        decision = PreflightDecision::PruneThenProceed {
                            backups_to_prune: i + 1,
                            prune_bytes: freed,
                        };
                        break;
                    }
                }
            }
            decision
        }
    };
    Preflight {
        free_bytes,
        required_free_bytes: required,
        decision,
    }
}

/// Available space (bytes usable by an unprivileged process,
/// `f_bavail * f_frsize`) on the volume containing `path` — the
/// nearest existing ancestor is stat'ed, so `path` itself need not
/// exist yet.
///
/// Linux/glibc-or-musl via hand-declared `statvfs` FFI (the struct
/// is read through an oversized zeroed buffer; only the leading
/// fields `f_bsize/f_frsize/f_blocks/f_bfree/f_bavail`, whose
/// layout agrees across glibc and musl, are interpreted). Returns
/// `None` on other platforms or on error; callers degrade per
/// [`UnknownSpacePolicy`]. Note statvfs cannot see container /
/// cgroup disk quotas — that is what
/// [`CheckpointPolicy::free_space_override`] is for.
pub fn available_space_bytes(path: &Path) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        extern "C" {
            fn statvfs(path: *const std::ffi::c_char, buf: *mut u64) -> i32;
        }
        let mut dir = path;
        loop {
            if dir.exists() {
                break;
            }
            dir = dir.parent()?;
        }
        let c_path = CString::new(dir.as_os_str().as_bytes()).ok()?;
        // struct statvfs is 112 bytes on glibc x86_64/aarch64;
        // 32 u64 = 256 bytes of zeroed slack covers any libc.
        let mut buf = [0u64; 32];
        let rc = unsafe { statvfs(c_path.as_ptr(), buf.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        let f_bsize = buf[0];
        let f_frsize = if buf[1] != 0 { buf[1] } else { f_bsize };
        let f_bavail = buf[4];
        if f_frsize == 0 {
            return None;
        }
        Some(f_bavail.saturating_mul(f_frsize))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        None
    }
}

/// One retained backup checkpoint (`<name>.bak-<step>` sibling of
/// the latest checkpoint).
#[derive(Clone, Debug)]
pub struct CheckpointBackup {
    pub path: PathBuf,
    /// Step parsed from the `.bak-<step>` suffix, when numeric.
    pub step: Option<usize>,
    pub bytes: u64,
    /// Modification time, seconds since epoch (0 if unknown).
    pub modified_unix_secs: u64,
}

fn backup_prefix(path: &Path) -> Option<String> {
    path.file_name()
        .map(|n| format!("{}.bak-", n.to_string_lossy()))
}

/// List backup checkpoints for `path`, oldest first (by step when
/// both have one, else by modification time). A missing directory
/// yields an empty list, not an error.
pub fn list_checkpoint_backups(path: &Path) -> Vec<CheckpointBackup> {
    let (Some(parent), Some(prefix)) = (path.parent(), backup_prefix(path)) else {
        return Vec::new();
    };
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let Ok(entries) = std::fs::read_dir(parent) else {
        return Vec::new();
    };
    let mut backups: Vec<CheckpointBackup> = entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let suffix = name.strip_prefix(&prefix)?;
            let meta = entry.metadata().ok()?;
            if !meta.is_file() {
                return None;
            }
            Some(CheckpointBackup {
                path: entry.path(),
                step: suffix.parse::<usize>().ok(),
                bytes: meta.len(),
                modified_unix_secs: meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
            })
        })
        .collect();
    backups.sort_by(|a, b| match (a.step, b.step) {
        (Some(x), Some(y)) => x.cmp(&y).then(a.modified_unix_secs.cmp(&b.modified_unix_secs)),
        _ => a
            .modified_unix_secs
            .cmp(&b.modified_unix_secs)
            .then(a.path.cmp(&b.path)),
    });
    backups
}

/// Result of pruning backups.
#[derive(Clone, Debug, Default)]
pub struct PruneReport {
    pub removed: Vec<PathBuf>,
    pub freed_bytes: u64,
}

/// Delete oldest backups of `path`, keeping the newest `keep_baks`.
/// The latest checkpoint at `path` itself is never touched here.
/// Individual removal failures are reported in the returned error
/// only if nothing could be removed; partial progress is returned
/// as a report (freeing some space beats freeing none).
pub fn prune_checkpoint_backups(path: &Path, keep_baks: usize) -> io::Result<PruneReport> {
    let backups = list_checkpoint_backups(path);
    let mut report = PruneReport::default();
    if backups.len() <= keep_baks {
        return Ok(report);
    }
    let remove_count = backups.len() - keep_baks;
    let mut last_err: Option<io::Error> = None;
    for backup in &backups[..remove_count] {
        match std::fs::remove_file(&backup.path) {
            Ok(()) => {
                report.freed_bytes += backup.bytes;
                report.removed.push(backup.path.clone());
            }
            Err(e) => last_err = Some(e),
        }
    }
    if report.removed.is_empty() {
        if let Some(e) = last_err {
            return Err(e);
        }
    }
    Ok(report)
}

/// Read the trainer step from an MFCK checkpoint header
/// (`magic | version u32 | step u64`), if `path` is one. Used to
/// name backups by the step they actually contain.
pub fn mfck_step(path: &Path) -> Option<usize> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut head = [0u8; 16];
    f.read_exact(&mut head).ok()?;
    if &head[0..4] != b"MFCK" {
        return None;
    }
    Some(u64::from_le_bytes(head[8..16].try_into().ok()?) as usize)
}

/// Rotate the current latest checkpoint at `path` to a
/// `<name>.bak-<step>` sibling (step from the MFCK header when
/// readable, else `step_hint`, else current time). Returns the
/// backup path, or `None` when there is no current checkpoint.
/// Called only after the replacement tmp file is fully written and
/// fsynced, immediately before renaming it into place — so the
/// window with no file at `path` is two renames wide, and a crash
/// inside it leaves the backup loadable by name.
pub fn rotate_current_to_backup(
    path: &Path,
    step_hint: Option<usize>,
) -> io::Result<Option<PathBuf>> {
    if !path.exists() {
        return Ok(None);
    }
    let step = mfck_step(path).or(step_hint);
    let suffix = match step {
        Some(s) => s.to_string(),
        None => now_unix_secs().to_string(),
    };
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "checkpoint".into());
    let backup = path.with_file_name(format!("{file_name}.bak-{suffix}"));
    std::fs::rename(path, &backup)?;
    Ok(Some(backup))
}

/// Tmp sibling used while writing `path`:
/// `.<name>.tmp-<pid>` in the same directory (same filesystem, so
/// the final rename is atomic). The pid suffix keeps two processes
/// from clobbering each other's tmp; the leading dot keeps it out
/// of casual listings.
pub fn tmp_path_for(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "checkpoint".into());
    path.with_file_name(format!(".{file_name}.tmp-{}", std::process::id()))
}

/// Remove stale tmp files for `path` (left by a crashed save).
/// Returns how many were removed. Assumes a single writer process
/// per checkpoint path — the training setup this crate targets;
/// do not run two trainers against one checkpoint path.
pub fn cleanup_stale_tmps(path: &Path) -> usize {
    let Some(parent) = path.parent() else {
        return 0;
    };
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let prefix = format!(".{file_name}.tmp-");
    let Ok(entries) = std::fs::read_dir(parent) else {
        return 0;
    };
    let mut removed = 0;
    for entry in entries.flatten() {
        if entry.file_name().to_string_lossy().starts_with(&prefix)
            && std::fs::remove_file(entry.path()).is_ok()
        {
            removed += 1;
        }
    }
    removed
}

struct CountingWriter<W: Write> {
    inner: W,
    bytes: u64,
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.bytes += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Write the tmp sibling for `path` via `write_fn`, flush, and
/// fsync the file before returning `(tmp_path, bytes_written)`.
/// On any error the tmp file is removed and the error returned;
/// whatever was at `path` is untouched. Pair with
/// [`commit_tmp_file`] (or [`discard_tmp_file`] to abandon).
pub fn write_tmp_file(
    path: &Path,
    write_fn: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> io::Result<(PathBuf, u64)> {
    let tmp = tmp_path_for(path);
    let result = (|| -> io::Result<u64> {
        let file = std::fs::File::create(&tmp)?;
        let mut writer = CountingWriter {
            inner: io::BufWriter::with_capacity(1 << 20, file),
            bytes: 0,
        };
        write_fn(&mut writer)?;
        writer.flush()?;
        let bytes = writer.bytes;
        let file = writer
            .inner
            .into_inner()
            .map_err(|e| e.into_error())?;
        // fsync before rename: after a power loss, the renamed
        // file must not be a zero-length shell.
        file.sync_all()?;
        Ok(bytes)
    })();
    match result {
        Ok(bytes) => Ok((tmp, bytes)),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// fsync a directory so a rename inside it survives power loss.
/// Unix only; a no-op elsewhere (and on filesystems that reject
/// directory fsync, the error is swallowed — the rename already
/// happened, this is durability hardening, not correctness).
pub fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    {
        if let Ok(f) = std::fs::File::open(dir) {
            let _ = f.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
}

/// Rename a tmp file written by [`write_tmp_file`] onto `path`
/// and fsync the containing directory. This is the atomic commit
/// point of a checkpoint save.
pub fn commit_tmp_file(tmp: &Path, path: &Path) -> io::Result<()> {
    std::fs::rename(tmp, path)?;
    if let Some(parent) = path.parent() {
        sync_dir(if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        });
    }
    Ok(())
}

/// Abandon a tmp file (best effort).
pub fn discard_tmp_file(tmp: &Path) {
    let _ = std::fs::remove_file(tmp);
}

/// Atomically write `bytes` to `path` (tmp + fsync + rename +
/// dir fsync). For small files (heartbeat); checkpoints stream
/// through [`write_tmp_file`] instead of materializing gigabytes.
pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> io::Result<u64> {
    let (tmp, n) = write_tmp_file(path, |w| w.write_all(bytes))?;
    commit_tmp_file(&tmp, path)?;
    Ok(n)
}

/// True for ENOSPC (raw OS error 28 on Linux/POSIX). Such errors
/// are not retried and are reported as "skipped", not "failed":
/// the remedy is freeing disk, not trying again.
pub fn is_disk_full(err: &io::Error) -> bool {
    err.raw_os_error() == Some(28)
}

/// Result of a guarded checkpoint save. `Skipped`/`Failed` are
/// normal, alerted outcomes — never a reason to crash training.
#[derive(Clone, Debug)]
pub enum CheckpointSaveOutcome {
    Saved {
        path: PathBuf,
        bytes: u64,
        attempts: usize,
        /// Backup the previous latest was rotated to, if any.
        rotated_backup: Option<PathBuf>,
        /// Backups pruned (before write for space, or after write
        /// for rotation retention).
        pruned_backups: usize,
    },
    /// Not attempted: preflight said it cannot fit (or free space
    /// unknown under a skip policy, or ENOSPC mid-write).
    Skipped { path: PathBuf, reason: String },
    /// Attempted `attempts` times, all IO-failed. Previous
    /// checkpoint intact.
    Failed {
        path: PathBuf,
        reason: String,
        attempts: usize,
    },
}

impl CheckpointSaveOutcome {
    pub fn is_saved(&self) -> bool {
        matches!(self, CheckpointSaveOutcome::Saved { .. })
    }

    pub fn summary(&self) -> String {
        match self {
            CheckpointSaveOutcome::Saved {
                path,
                bytes,
                attempts,
                pruned_backups,
                ..
            } => format!(
                "saved {} ({:.2} GiB, attempt {attempts}, pruned {pruned_backups} backup(s))",
                path.display(),
                *bytes as f64 / (1u64 << 30) as f64
            ),
            CheckpointSaveOutcome::Skipped { path, reason } => {
                format!("skipped save to {}: {reason}", path.display())
            }
            CheckpointSaveOutcome::Failed {
                path,
                reason,
                attempts,
            } => format!(
                "save to {} failed after {attempts} attempt(s): {reason}",
                path.display()
            ),
        }
    }
}

// ---------------------------------------------------------------------
// Numeric guard: non-finite skip counting, spikes, rollback trigger
// ---------------------------------------------------------------------

/// Thresholds for [`NumericGuard`]. Defaults are conservative: a
/// single NaN batch (bad window, transient) only skips its step —
/// parameters are not updated, so state is not corrupted — but
/// five in a row means the state itself is diverged and rolling
/// back beats burning GPU hours.
#[derive(Clone, Debug)]
pub struct GuardConfig {
    /// Consecutive non-finite steps that trigger a rollback.
    /// Default 5.
    pub max_consecutive_nonfinite: usize,
    /// Whether rollback is attempted at all. Default true; when
    /// false, non-finite steps just keep skipping (bakeoff
    /// behavior) and counting.
    pub rollback_enabled: bool,
    /// Cap on successful rollbacks per run; beyond it the trainer
    /// stops with a loud error instead of loop-rolling-back
    /// forever (a checkpoint that re-diverges deterministically
    /// needs a human, not another retry). 0 = unlimited.
    /// Default 3.
    pub max_rollbacks: usize,
    /// Grad norm above `factor * EMA(norm)` counts as a spike
    /// (recorded + alerted; the step still proceeds, clipping
    /// bounds it). Default 10.
    pub grad_spike_factor: f32,
    /// Finite samples required before spike detection arms (early
    /// training norms are legitimately wild). Default 20.
    pub grad_spike_min_samples: usize,
    /// EMA weight for the grad-norm baseline. Default 0.05.
    pub grad_ema_alpha: f32,
}

impl Default for GuardConfig {
    fn default() -> Self {
        GuardConfig {
            max_consecutive_nonfinite: 5,
            rollback_enabled: true,
            max_rollbacks: 3,
            grad_spike_factor: 10.0,
            grad_spike_min_samples: 20,
            grad_ema_alpha: 0.05,
        }
    }
}

impl GuardConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_consecutive_nonfinite == 0 {
            return Err("GuardConfig.max_consecutive_nonfinite must be >= 1".into());
        }
        if !self.grad_spike_factor.is_finite() || self.grad_spike_factor <= 1.0 {
            return Err("GuardConfig.grad_spike_factor must be finite and > 1".into());
        }
        if !(0.0..=1.0).contains(&self.grad_ema_alpha) || self.grad_ema_alpha == 0.0 {
            return Err("GuardConfig.grad_ema_alpha must be in (0, 1]".into());
        }
        Ok(())
    }
}

/// What the trainer should do with a step, per the guard. `Skip`
/// and `Rollback` both mean "do not apply the optimizer update"
/// (the existing bakeoff non-finite semantics); `Rollback`
/// additionally asks the trainer to reload the last good
/// checkpoint after the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardAction {
    Proceed,
    Skip { consecutive_nonfinite: usize },
    Rollback { consecutive_nonfinite: usize },
}

/// A recorded grad-norm spike.
#[derive(Clone, Copy, Debug)]
pub struct GradSpike {
    pub step: usize,
    pub grad_norm: f32,
    /// EMA baseline the norm was compared against.
    pub baseline: f32,
}

/// Guard verdict for one step.
#[derive(Clone, Copy, Debug)]
pub struct GuardObservation {
    pub action: GuardAction,
    pub nonfinite: bool,
    pub spike: Option<GradSpike>,
}

/// Cumulative guard counters, for logs and soak summaries.
#[derive(Clone, Copy, Debug, Default)]
pub struct GuardStats {
    pub total_nonfinite: usize,
    pub consecutive_nonfinite: usize,
    pub total_spikes: usize,
    pub last_spike: Option<GradSpike>,
    pub rollbacks_done: usize,
    pub grad_norm_ema: Option<f32>,
}

/// Stateful numeric guard. Pure logic (no IO): the trainer feeds
/// it each step's loss/grad-norm and acts on the verdict, which
/// keeps the fault-injection tests trivial.
#[derive(Clone, Debug)]
pub struct NumericGuard {
    config: GuardConfig,
    consecutive_nonfinite: usize,
    total_nonfinite: usize,
    total_spikes: usize,
    last_spike: Option<GradSpike>,
    rollbacks_done: usize,
    grad_ema: Option<f32>,
    finite_samples: usize,
}

impl NumericGuard {
    pub fn new(config: GuardConfig) -> NumericGuard {
        NumericGuard {
            config,
            consecutive_nonfinite: 0,
            total_nonfinite: 0,
            total_spikes: 0,
            last_spike: None,
            rollbacks_done: 0,
            grad_ema: None,
            finite_samples: 0,
        }
    }

    pub fn config(&self) -> &GuardConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: GuardConfig) {
        self.config = config;
    }

    /// Observe one step's mean loss and pre-clip grad norm.
    pub fn observe(&mut self, step: usize, loss: f32, grad_norm: f32) -> GuardObservation {
        if !(loss.is_finite() && grad_norm.is_finite()) {
            self.consecutive_nonfinite += 1;
            self.total_nonfinite += 1;
            let action = if self.config.rollback_enabled
                && self.consecutive_nonfinite >= self.config.max_consecutive_nonfinite
            {
                GuardAction::Rollback {
                    consecutive_nonfinite: self.consecutive_nonfinite,
                }
            } else {
                GuardAction::Skip {
                    consecutive_nonfinite: self.consecutive_nonfinite,
                }
            };
            return GuardObservation {
                action,
                nonfinite: true,
                spike: None,
            };
        }
        self.consecutive_nonfinite = 0;
        self.finite_samples += 1;
        let mut spike = None;
        match self.grad_ema {
            None => self.grad_ema = Some(grad_norm),
            Some(ema) => {
                if self.finite_samples >= self.config.grad_spike_min_samples
                    && ema > 0.0
                    && grad_norm > self.config.grad_spike_factor * ema
                {
                    let s = GradSpike {
                        step,
                        grad_norm,
                        baseline: ema,
                    };
                    self.total_spikes += 1;
                    self.last_spike = Some(s);
                    spike = Some(s);
                    // Do not fold the spike into the baseline: it
                    // would mask the next one.
                } else {
                    let a = self.config.grad_ema_alpha;
                    self.grad_ema = Some(ema + a * (grad_norm - ema));
                }
            }
        }
        GuardObservation {
            action: GuardAction::Proceed,
            nonfinite: false,
            spike,
        }
    }

    /// Record that a rollback was attempted. The consecutive
    /// counter resets either way — if the reload failed (or no
    /// checkpoint existed), re-triggering every step would spam
    /// alerts and reload attempts; the next trigger needs another
    /// full run of non-finite steps.
    pub fn note_rollback_attempt(&mut self, succeeded: bool) {
        if succeeded {
            self.rollbacks_done += 1;
        }
        self.consecutive_nonfinite = 0;
    }

    /// Reset the consecutive counter (e.g. after a manual
    /// checkpoint load).
    pub fn reset_consecutive(&mut self) {
        self.consecutive_nonfinite = 0;
    }

    pub fn stats(&self) -> GuardStats {
        GuardStats {
            total_nonfinite: self.total_nonfinite,
            consecutive_nonfinite: self.consecutive_nonfinite,
            total_spikes: self.total_spikes,
            last_spike: self.last_spike,
            rollbacks_done: self.rollbacks_done,
            grad_norm_ema: self.grad_ema,
        }
    }
}

// ---------------------------------------------------------------------
// Resource monitor: host RSS, file descriptors, device allocator
// ---------------------------------------------------------------------

/// Snapshot of the ROCm caching allocator, as the stability layer
/// needs it. Filled from `rocm::allocator_stats()` in ROCm builds
/// ([`device_memory_snapshot`]); injected by hand in tests.
///
/// Interface note for the allocator owner: `bytes_live` /
/// `bytes_cached` / `bytes_peak_live` plus hit/miss counters exist
/// today and are enough for leak/growth detection. Still missing
/// for true fragmentation diagnosis: per-size-class bucket counts,
/// largest cached block, allocation-failure count, and total/free
/// device memory (hipMemGetInfo). When those land, extend this
/// struct — the monitor's thresholds are the consumer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceMemorySnapshot {
    pub bytes_live: u64,
    pub bytes_cached: u64,
    pub bytes_peak_live: u64,
    pub allocations: u64,
    pub cache_hits: u64,
    pub hip_malloc_calls: u64,
}

/// Current device allocator snapshot, or `None` in non-ROCm
/// builds (CPU runs simply skip device checks).
pub fn device_memory_snapshot() -> Option<DeviceMemorySnapshot> {
    #[cfg(feature = "rocm")]
    {
        let s = crate::rocm::allocator_stats();
        Some(DeviceMemorySnapshot {
            bytes_live: s.bytes_live as u64,
            bytes_cached: s.bytes_cached as u64,
            bytes_peak_live: s.bytes_peak_live as u64,
            allocations: s.allocations,
            cache_hits: s.cache_hits,
            hip_malloc_calls: s.hip_malloc_calls,
        })
    }
    #[cfg(not(feature = "rocm"))]
    {
        None
    }
}

/// Thresholds for [`StabilityMonitor`]. Growth is measured from
/// the first sample (the baseline — take it after warmup, or call
/// [`StabilityMonitor::reset_baseline`] once shapes stabilize).
#[derive(Clone, Debug)]
pub struct MonitorConfig {
    /// RSS growth over baseline that warns. Default 512 MiB.
    pub rss_growth_warn_bytes: u64,
    /// Absolute RSS that warns, if set. Default `None`.
    pub rss_absolute_warn_bytes: Option<u64>,
    /// Open-fd growth over baseline that warns. Default 64.
    pub fd_growth_warn: usize,
    /// Absolute open-fd count that warns. Default 1024 (typical
    /// soft limit is 1024; hitting it breaks checkpoint saves).
    pub fd_absolute_warn: usize,
    /// Device bytes_live growth over baseline that warns.
    /// Default 256 MiB. Live bytes should be flat in steady state
    /// (same shapes every step); growth means a leak or a shape
    /// change.
    pub device_live_growth_warn_bytes: u64,
    /// Cached-bytes level above which fragmentation is considered:
    /// warns when `bytes_cached` exceeds both this (default
    /// 256 MiB) and `device_cached_ratio_warn * bytes_live`.
    /// Cached blocks are reusable, not leaked — the warning means
    /// "consider `empty_cache()` between phases", never during
    /// graph capture.
    pub device_cached_warn_bytes: u64,
    pub device_cached_ratio_warn: f32,
    /// Samples retained in history. Default 128.
    pub history_capacity: usize,
}

impl Default for MonitorConfig {
    fn default() -> Self {
        MonitorConfig {
            rss_growth_warn_bytes: 512 << 20,
            rss_absolute_warn_bytes: None,
            fd_growth_warn: 64,
            fd_absolute_warn: 1024,
            device_live_growth_warn_bytes: 256 << 20,
            device_cached_warn_bytes: 256 << 20,
            device_cached_ratio_warn: 4.0,
            history_capacity: 128,
        }
    }
}

impl MonitorConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.device_cached_ratio_warn.is_finite() || self.device_cached_ratio_warn <= 0.0 {
            return Err("MonitorConfig.device_cached_ratio_warn must be positive finite".into());
        }
        if self.history_capacity == 0 {
            return Err("MonitorConfig.history_capacity must be >= 1".into());
        }
        Ok(())
    }
}

/// One resource sample. `None` fields mean "not measurable here"
/// (non-Linux host, non-ROCm build) and are skipped, not zeroed.
#[derive(Clone, Copy, Debug)]
pub struct ResourceSample {
    pub step: usize,
    pub rss_bytes: Option<u64>,
    pub fd_count: Option<usize>,
    pub device: Option<DeviceMemorySnapshot>,
}

/// A monitor warning, convertible to a [`StabilityAlert`].
#[derive(Clone, Debug)]
pub struct StabilityWarning {
    pub kind: &'static str,
    pub message: String,
}

impl StabilityWarning {
    pub fn to_alert(&self, step: usize) -> StabilityAlert {
        StabilityAlert::new(
            AlertLevel::Warning,
            self.kind,
            Some(step),
            self.message.clone(),
        )
    }
}

/// Result of one monitor check.
#[derive(Clone, Debug)]
pub struct StabilityReport {
    pub sample: ResourceSample,
    pub warnings: Vec<StabilityWarning>,
}

impl StabilityReport {
    pub fn is_healthy(&self) -> bool {
        self.warnings.is_empty()
    }
}

/// Parse `VmRSS:` (kB) out of `/proc/self/status` contents.
/// Pure, for testability.
pub fn parse_vmrss_bytes(status: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

/// Current process RSS in bytes (Linux `/proc/self/status`).
pub fn process_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_vmrss_bytes(&status)
}

/// Current open file descriptor count (Linux `/proc/self/fd`).
/// Note the directory read itself holds one fd while counting;
/// the count is consistent across samples, which is what growth
/// detection needs.
pub fn open_fd_count() -> Option<usize> {
    let entries = std::fs::read_dir("/proc/self/fd").ok()?;
    Some(entries.count())
}

/// Periodic resource checker. Call [`check`](StabilityMonitor::check)
/// every N steps (the trainer does this per
/// `StabilityConfig::monitor_every_steps`); each call samples
/// RSS/fds/device and compares against the baseline.
#[derive(Clone, Debug)]
pub struct StabilityMonitor {
    config: MonitorConfig,
    baseline_step: Option<usize>,
    baseline_rss: Option<u64>,
    baseline_fd: Option<usize>,
    baseline_device_live: Option<u64>,
    history: VecDeque<ResourceSample>,
}

impl StabilityMonitor {
    pub fn new(config: MonitorConfig) -> StabilityMonitor {
        StabilityMonitor {
            config,
            baseline_step: None,
            baseline_rss: None,
            baseline_fd: None,
            baseline_device_live: None,
            history: VecDeque::new(),
        }
    }

    pub fn config(&self) -> &MonitorConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: MonitorConfig) {
        self.config = config;
    }

    /// Forget the baseline; the next sample becomes the new one.
    /// Call after warmup / shape changes so steady-state growth
    /// is what gets measured.
    pub fn reset_baseline(&mut self) {
        self.baseline_step = None;
        self.baseline_rss = None;
        self.baseline_fd = None;
        self.baseline_device_live = None;
    }

    pub fn history(&self) -> &VecDeque<ResourceSample> {
        &self.history
    }

    /// Sample the real process/device at `step` and check it.
    pub fn check(&mut self, step: usize) -> StabilityReport {
        self.check_sample(ResourceSample {
            step,
            rss_bytes: process_rss_bytes(),
            fd_count: open_fd_count(),
            device: device_memory_snapshot(),
        })
    }

    /// [`check`](StabilityMonitor::check) plus alert callback:
    /// every warning is also pushed to `sink`.
    pub fn check_with_callback(
        &mut self,
        step: usize,
        sink: &mut dyn FnMut(&StabilityAlert),
    ) -> StabilityReport {
        let report = self.check(step);
        for warning in &report.warnings {
            sink(&warning.to_alert(step));
        }
        report
    }

    /// Check an injected sample (fault-injection tests, soak
    /// runs with synthetic device numbers).
    pub fn check_sample(&mut self, sample: ResourceSample) -> StabilityReport {
        let cfg = &self.config;
        let mut warnings = Vec::new();
        if self.baseline_step.is_none() {
            self.baseline_step = Some(sample.step);
        }
        let baseline_step = self.baseline_step.unwrap_or(sample.step);
        let steps_since = sample.step.saturating_sub(baseline_step);

        if let Some(rss) = sample.rss_bytes {
            match self.baseline_rss {
                None => self.baseline_rss = Some(rss),
                Some(base) => {
                    let growth = rss.saturating_sub(base);
                    if growth > cfg.rss_growth_warn_bytes {
                        let rate = if steps_since > 0 {
                            format!(
                                ", {:.1} MiB/1000 steps",
                                growth as f64 / (1u64 << 20) as f64 * 1000.0
                                    / steps_since as f64
                            )
                        } else {
                            String::new()
                        };
                        warnings.push(StabilityWarning {
                            kind: "rss_growth",
                            message: format!(
                                "host RSS grew {:.1} MiB over baseline \
                                 ({:.1} -> {:.1} MiB since step {baseline_step}{rate}); \
                                 possible host memory leak",
                                growth as f64 / (1u64 << 20) as f64,
                                base as f64 / (1u64 << 20) as f64,
                                rss as f64 / (1u64 << 20) as f64,
                            ),
                        });
                    }
                }
            }
            if let Some(limit) = cfg.rss_absolute_warn_bytes {
                if rss > limit {
                    warnings.push(StabilityWarning {
                        kind: "rss_absolute",
                        message: format!(
                            "host RSS {:.1} MiB exceeds configured limit {:.1} MiB",
                            rss as f64 / (1u64 << 20) as f64,
                            limit as f64 / (1u64 << 20) as f64,
                        ),
                    });
                }
            }
        }

        if let Some(fd) = sample.fd_count {
            match self.baseline_fd {
                None => self.baseline_fd = Some(fd),
                Some(base) => {
                    if fd.saturating_sub(base) > cfg.fd_growth_warn {
                        warnings.push(StabilityWarning {
                            kind: "fd_growth",
                            message: format!(
                                "open file descriptors grew {base} -> {fd} since step \
                                 {baseline_step}; possible fd leak (checkpoint/heartbeat \
                                 files not closed?)"
                            ),
                        });
                    }
                }
            }
            if fd > cfg.fd_absolute_warn {
                warnings.push(StabilityWarning {
                    kind: "fd_absolute",
                    message: format!(
                        "open file descriptors {fd} exceeds warn level {} \
                         (soft limit exhaustion breaks checkpoint saves)",
                        cfg.fd_absolute_warn
                    ),
                });
            }
        }

        if let Some(dev) = sample.device {
            match self.baseline_device_live {
                None => self.baseline_device_live = Some(dev.bytes_live),
                Some(base) => {
                    let growth = dev.bytes_live.saturating_sub(base);
                    if growth > cfg.device_live_growth_warn_bytes {
                        warnings.push(StabilityWarning {
                            kind: "device_live_growth",
                            message: format!(
                                "device allocator bytes_live grew {:.1} MiB over baseline \
                                 ({:.1} -> {:.1} MiB since step {baseline_step}, peak \
                                 {:.1} MiB); steady-state shapes should be flat — \
                                 possible device memory leak",
                                growth as f64 / (1u64 << 20) as f64,
                                base as f64 / (1u64 << 20) as f64,
                                dev.bytes_live as f64 / (1u64 << 20) as f64,
                                dev.bytes_peak_live as f64 / (1u64 << 20) as f64,
                            ),
                        });
                    }
                }
            }
            if dev.bytes_cached > cfg.device_cached_warn_bytes
                && (dev.bytes_cached as f64)
                    > cfg.device_cached_ratio_warn as f64 * dev.bytes_live.max(1) as f64
            {
                warnings.push(StabilityWarning {
                    kind: "device_fragmentation",
                    message: format!(
                        "device allocator holds {:.1} MiB cached vs {:.1} MiB live \
                         (ratio {:.1}x); cached blocks are reusable, not leaked, but \
                         consider empty_cache() between phases (never during graph \
                         capture)",
                        dev.bytes_cached as f64 / (1u64 << 20) as f64,
                        dev.bytes_live as f64 / (1u64 << 20) as f64,
                        dev.bytes_cached as f64 / dev.bytes_live.max(1) as f64,
                    ),
                });
            }
        }

        self.history.push_back(sample);
        while self.history.len() > cfg.history_capacity {
            self.history.pop_front();
        }
        StabilityReport { sample, warnings }
    }
}

// ---------------------------------------------------------------------
// Heartbeat file (watchdog interface)
// ---------------------------------------------------------------------

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Liveness record written atomically by the trainer and read by
/// `scripts/watchdog.py`. One JSON object:
/// `{"step": N, "loss": X, "tok_per_s": Y, "tokens": T,
///   "unix_time": S, "pid": P}` — non-finite loss/tok_per_s are
/// emitted as `null` so strict JSON parsers accept the file.
#[derive(Clone, Copy, Debug)]
pub struct Heartbeat {
    pub step: usize,
    pub loss: f32,
    pub tok_per_s: f64,
    pub tokens_seen: u64,
    pub unix_time_secs: u64,
    pub pid: u32,
}

impl Heartbeat {
    pub fn now(step: usize, loss: f32, tok_per_s: f64, tokens_seen: u64) -> Heartbeat {
        Heartbeat {
            step,
            loss,
            tok_per_s,
            tokens_seen,
            unix_time_secs: now_unix_secs(),
            pid: std::process::id(),
        }
    }

    pub fn to_json(&self) -> String {
        fn num(v: f64) -> String {
            if v.is_finite() {
                format!("{v:.4}")
            } else {
                "null".into()
            }
        }
        format!(
            "{{\"step\": {}, \"loss\": {}, \"tok_per_s\": {}, \"tokens\": {}, \
             \"unix_time\": {}, \"pid\": {}}}",
            self.step,
            num(self.loss as f64),
            num(self.tok_per_s),
            self.tokens_seen,
            self.unix_time_secs,
            self.pid
        )
    }

    /// Parse a heartbeat JSON object (the exact shape
    /// [`to_json`](Heartbeat::to_json) emits; tolerant of field
    /// order and whitespace). `null` loss/tok_per_s parse back as
    /// NaN.
    pub fn parse_json(text: &str) -> Option<Heartbeat> {
        fn field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
            let pat = format!("\"{key}\"");
            let start = text.find(&pat)? + pat.len();
            let rest = text[start..].trim_start().strip_prefix(':')?.trim_start();
            let end = rest
                .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
                .unwrap_or(rest.len());
            Some(&rest[..end])
        }
        fn f64_field(text: &str, key: &str) -> Option<f64> {
            match field(text, key)? {
                "null" => Some(f64::NAN),
                v => v.parse().ok(),
            }
        }
        Some(Heartbeat {
            step: field(text, "step")?.parse().ok()?,
            loss: f64_field(text, "loss")? as f32,
            tok_per_s: f64_field(text, "tok_per_s")?,
            tokens_seen: field(text, "tokens")?.parse().ok()?,
            unix_time_secs: field(text, "unix_time")?.parse().ok()?,
            pid: field(text, "pid")?.parse().ok()?,
        })
    }

    /// Atomically replace the heartbeat file at `path`
    /// (tmp + rename; a watchdog reading concurrently sees either
    /// the old or the new record, never a torn one).
    pub fn write(&self, path: &Path) -> io::Result<()> {
        atomic_write_bytes(path, self.to_json().as_bytes())?;
        Ok(())
    }

    pub fn read(path: &Path) -> io::Result<Heartbeat> {
        let text = std::fs::read_to_string(path)?;
        Heartbeat::parse_json(&text).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "unparseable heartbeat file")
        })
    }
}

// ---------------------------------------------------------------------
// Signal handling (SIGTERM/SIGINT -> save checkpoint, then exit)
// ---------------------------------------------------------------------

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn shutdown_signal_handler(_sig: i32) {
    // Async-signal-safe: one atomic store, nothing else. The
    // trainer notices between steps and does the checkpoint save
    // from normal code.
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

/// Install SIGTERM/SIGINT handlers that set the shutdown flag
/// (hand-declared libc `signal` FFI; std has no signal API and
/// this crate takes no dependencies). Returns false on non-Unix
/// platforms, where the flag can still be set via
/// [`request_shutdown`].
///
/// Semantics: the first signal asks the trainer to save (if
/// configured) and stop at the next step boundary — a step can
/// take ~15 s at 262k tokens/step, and the save itself writes
/// gigabytes, so allow minutes before escalating. The handler
/// stays installed; a second signal does not force-exit (that
/// could land mid-save). Use the watchdog / SIGKILL as the
/// escalation path, knowing the last completed checkpoint and
/// its backup survive either way.
pub fn install_shutdown_handlers() -> bool {
    #[cfg(unix)]
    {
        extern "C" {
            fn signal(signum: i32, handler: usize) -> usize;
        }
        const SIGINT: i32 = 2;
        const SIGTERM: i32 = 15;
        let handler = shutdown_signal_handler as extern "C" fn(i32) as usize;
        let r1 = unsafe { signal(SIGINT, handler) };
        let r2 = unsafe { signal(SIGTERM, handler) };
        // SIG_ERR is (sighandler_t)-1.
        r1 != usize::MAX && r2 != usize::MAX
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// True after SIGTERM/SIGINT (with handlers installed) or
/// [`request_shutdown`].
pub fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::SeqCst)
}

/// Set the shutdown flag programmatically (embedders, tests).
pub fn request_shutdown() {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

/// Clear the shutdown flag (after handling it, or in tests).
pub fn clear_shutdown_request() {
    SHUTDOWN_REQUESTED.store(false, Ordering::SeqCst);
}

// ---------------------------------------------------------------------
// Aggregate config
// ---------------------------------------------------------------------

/// Everything the trainer's stability layer needs, in one
/// settable bundle (`Trainer::set_stability_config`). Defaults:
/// guard + monitor on, checkpoint policy as documented on
/// [`CheckpointPolicy`], heartbeat off (opt-in path), shutdown
/// handling off (opt-in: a library must not hijack the host
/// process's signals unasked — see
/// `Trainer::enable_shutdown_handling`).
#[derive(Clone, Debug)]
pub struct StabilityConfig {
    pub checkpoint: CheckpointPolicy,
    pub guard: GuardConfig,
    pub monitor: MonitorConfig,
    /// Heartbeat file path; `None` disables heartbeat writes.
    pub heartbeat_path: Option<PathBuf>,
    /// Write the heartbeat every N steps. Default 1 (a step is
    /// ~15 s at full size; the write is a few hundred bytes).
    pub heartbeat_every_steps: usize,
    /// Run the resource monitor every N steps; `None` disables.
    /// Default every 100 steps.
    pub monitor_every_steps: Option<usize>,
    /// Checkpoint to roll back to on repeated non-finite steps.
    /// `None` falls back to the trainer's periodic `ckpt_path`.
    pub rollback_ckpt_path: Option<PathBuf>,
    /// Honor the shutdown flag between steps (save + stop).
    /// Default false; `Trainer::enable_shutdown_handling` turns
    /// this on and installs the signal handlers.
    pub honor_shutdown_signal: bool,
    /// On shutdown, save a checkpoint to the trainer's
    /// `ckpt_path` before stopping. Default true.
    pub save_on_shutdown: bool,
}

impl Default for StabilityConfig {
    fn default() -> Self {
        StabilityConfig {
            checkpoint: CheckpointPolicy::default(),
            guard: GuardConfig::default(),
            monitor: MonitorConfig::default(),
            heartbeat_path: None,
            heartbeat_every_steps: 1,
            monitor_every_steps: Some(100),
            rollback_ckpt_path: None,
            honor_shutdown_signal: false,
            save_on_shutdown: true,
        }
    }
}

impl StabilityConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.checkpoint.validate()?;
        self.guard.validate()?;
        self.monitor.validate()?;
        if self.heartbeat_every_steps == 0 {
            return Err("StabilityConfig.heartbeat_every_steps must be >= 1".into());
        }
        if let Some(0) = self.monitor_every_steps {
            return Err("StabilityConfig.monitor_every_steps must be >= 1 when set".into());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Tests (fault injection: fake free space, tmp residue, NaN runs,
// synthetic resource samples — all seconds-level, no GPU)
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        // Under the workspace volume, not /tmp: /tmp is often a
        // small tmpfs where disk-space assertions get flaky.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp")
            .join(format!(
                "morel-flow-stability-{tag}-{}",
                std::process::id()
            ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn preflight_disk_full_prune_and_skip() {
        let policy = CheckpointPolicy {
            safety_margin_bytes: 100,
            ..CheckpointPolicy::default()
        };
        // Plenty of space.
        let p = preflight_checkpoint(Some(10_000), 1_000, &policy, &[]);
        assert_eq!(p.decision, PreflightDecision::Proceed);
        assert_eq!(p.required_free_bytes, 1_100);
        // Exactly enough (new + margin).
        assert_eq!(
            preflight_checkpoint(Some(1_100), 1_000, &policy, &[]).decision,
            PreflightDecision::Proceed
        );
        // Short, but pruning the oldest backup (600) covers it.
        let p = preflight_checkpoint(Some(600), 1_000, &policy, &[600, 600]);
        assert_eq!(
            p.decision,
            PreflightDecision::PruneThenProceed {
                backups_to_prune: 1,
                prune_bytes: 600
            }
        );
        // Short even after pruning everything: skip, with shortfall.
        let p = preflight_checkpoint(Some(0), 1_000, &policy, &[600]);
        assert_eq!(
            p.decision,
            PreflightDecision::SkipInsufficient {
                shortfall_bytes: 500
            }
        );
        // Pruning disabled: straight to skip.
        let no_prune = CheckpointPolicy {
            prune_before_write_if_needed: false,
            ..policy.clone()
        };
        assert!(matches!(
            preflight_checkpoint(Some(600), 1_000, &no_prune, &[600]).decision,
            PreflightDecision::SkipInsufficient { .. }
        ));
        // Unknown space: both policies.
        assert_eq!(
            preflight_checkpoint(None, 1_000, &policy, &[]).decision,
            PreflightDecision::ProceedUnknownSpace
        );
        let skip_unknown = CheckpointPolicy {
            unknown_space: UnknownSpacePolicy::Skip,
            ..policy.clone()
        };
        assert_eq!(
            preflight_checkpoint(None, 1_000, &skip_unknown, &[]).decision,
            PreflightDecision::SkipUnknownSpace
        );
        // Budget math: (keep+1) checkpoints + margin.
        assert_eq!(checkpoint_disk_budget_bytes(1_000, &policy), 3 * 1_000 + 100);
    }

    #[test]
    fn available_space_measures_real_volume() {
        let dir = temp_dir("space");
        #[cfg(target_os = "linux")]
        {
            let free = available_space_bytes(&dir).expect("statvfs on temp dir");
            assert!(free > 0, "temp volume should report free space");
            // Non-existent nested path resolves via ancestor.
            let nested = dir.join("no/such/dir/ckpt.mfck");
            assert!(available_space_bytes(&nested).is_some());
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rotation_prune_and_tmp_residue() {
        let dir = temp_dir("rotate");
        let ckpt = dir.join("ckpt.mfck");
        // Save v1, rotate, save v2, rotate, save v3: two backups.
        for (step, body) in [(100usize, b"v1"), (200, b"v2"), (300, b"v3")] {
            if ckpt.exists() {
                let bak = rotate_current_to_backup(&ckpt, Some(step - 100))
                    .unwrap()
                    .unwrap();
                assert!(bak.exists());
            }
            atomic_write_bytes(&ckpt, body).unwrap();
        }
        assert_eq!(std::fs::read(&ckpt).unwrap(), b"v3");
        let backups = list_checkpoint_backups(&ckpt);
        assert_eq!(backups.len(), 2);
        assert_eq!(backups[0].step, Some(100), "oldest first");
        assert_eq!(backups[1].step, Some(200));
        // Prune to one backup: oldest goes, latest untouched.
        let report = prune_checkpoint_backups(&ckpt, 1).unwrap();
        assert_eq!(report.removed.len(), 1);
        assert_eq!(list_checkpoint_backups(&ckpt)[0].step, Some(200));
        assert_eq!(std::fs::read(&ckpt).unwrap(), b"v3");
        // A crashed save's tmp residue neither hides nor corrupts
        // the latest checkpoint, and cleanup removes it.
        let tmp = tmp_path_for(&ckpt);
        std::fs::write(&tmp, b"partial garbage").unwrap();
        assert_eq!(std::fs::read(&ckpt).unwrap(), b"v3");
        assert_eq!(cleanup_stale_tmps(&ckpt), 1);
        assert!(!tmp.exists());
        // Write failure mid-stream: tmp cleaned, old file intact.
        let err = write_tmp_file(&ckpt, |w| {
            w.write_all(b"half a checkpoint")?;
            Err(io::Error::new(io::ErrorKind::Other, "injected failure"))
        });
        assert!(err.is_err());
        assert!(!tmp_path_for(&ckpt).exists(), "failed tmp removed");
        assert_eq!(std::fs::read(&ckpt).unwrap(), b"v3");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn guard_nan_skip_rollback_and_spike() {
        let mut guard = NumericGuard::new(GuardConfig {
            max_consecutive_nonfinite: 3,
            grad_spike_min_samples: 5,
            ..GuardConfig::default()
        });
        // Finite steps proceed; baseline EMA forms.
        for step in 1..=10 {
            let obs = guard.observe(step, 2.0, 1.0);
            assert_eq!(obs.action, GuardAction::Proceed);
            assert!(obs.spike.is_none());
        }
        // Spike: 50x baseline, recorded, step still proceeds.
        let obs = guard.observe(11, 2.0, 50.0);
        assert_eq!(obs.action, GuardAction::Proceed);
        assert_eq!(obs.spike.unwrap().grad_norm, 50.0);
        assert_eq!(guard.stats().total_spikes, 1);
        // NaN loss, Inf grad: skip, skip, then rollback trigger.
        assert_eq!(
            guard.observe(12, f32::NAN, 1.0).action,
            GuardAction::Skip {
                consecutive_nonfinite: 1
            }
        );
        assert_eq!(
            guard.observe(13, 2.0, f32::INFINITY).action,
            GuardAction::Skip {
                consecutive_nonfinite: 2
            }
        );
        assert_eq!(
            guard.observe(14, f32::NAN, f32::NAN).action,
            GuardAction::Rollback {
                consecutive_nonfinite: 3
            }
        );
        guard.note_rollback_attempt(true);
        assert_eq!(guard.stats().rollbacks_done, 1);
        assert_eq!(guard.stats().consecutive_nonfinite, 0);
        assert_eq!(guard.stats().total_nonfinite, 3);
        // A finite step resets the consecutive run.
        guard.observe(15, f32::NAN, 1.0);
        assert_eq!(guard.stats().consecutive_nonfinite, 1);
        guard.observe(16, 1.9, 1.0);
        assert_eq!(guard.stats().consecutive_nonfinite, 0);
        // Rollback disabled: never triggers, keeps counting.
        let mut no_rollback = NumericGuard::new(GuardConfig {
            max_consecutive_nonfinite: 2,
            rollback_enabled: false,
            ..GuardConfig::default()
        });
        for step in 1..=4 {
            assert!(matches!(
                no_rollback.observe(step, f32::NAN, 1.0).action,
                GuardAction::Skip { .. }
            ));
        }
    }

    #[test]
    fn monitor_growth_warnings_from_injected_samples() {
        let mut monitor = StabilityMonitor::new(MonitorConfig {
            rss_growth_warn_bytes: 100 << 20,
            fd_growth_warn: 10,
            device_live_growth_warn_bytes: 50 << 20,
            ..MonitorConfig::default()
        });
        let base = ResourceSample {
            step: 0,
            rss_bytes: Some(1 << 30),
            fd_count: Some(20),
            device: Some(DeviceMemorySnapshot {
                bytes_live: 8 << 30,
                bytes_cached: 1 << 30,
                bytes_peak_live: 8 << 30,
                ..Default::default()
            }),
        };
        assert!(monitor.check_sample(base).is_healthy(), "baseline is quiet");
        // Small drift: still quiet.
        let drift = ResourceSample {
            step: 100,
            rss_bytes: Some((1 << 30) + (10 << 20)),
            fd_count: Some(25),
            device: Some(DeviceMemorySnapshot {
                bytes_live: (8 << 30) + (10 << 20),
                ..base.device.unwrap()
            }),
        };
        assert!(monitor.check_sample(drift).is_healthy());
        // Leaks everywhere: RSS +200MiB, fds +100, device live
        // +100MiB, cached ballooning past ratio.
        let leaky = ResourceSample {
            step: 200,
            rss_bytes: Some((1 << 30) + (200 << 20)),
            fd_count: Some(120),
            device: Some(DeviceMemorySnapshot {
                bytes_live: (8 << 30) + (100 << 20),
                bytes_cached: 40 << 30,
                bytes_peak_live: (8 << 30) + (100 << 20),
                ..Default::default()
            }),
        };
        let report = monitor.check_sample(leaky);
        let kinds: Vec<&str> = report.warnings.iter().map(|w| w.kind).collect();
        assert!(kinds.contains(&"rss_growth"), "{kinds:?}");
        assert!(kinds.contains(&"fd_growth"), "{kinds:?}");
        assert!(kinds.contains(&"device_live_growth"), "{kinds:?}");
        assert!(kinds.contains(&"device_fragmentation"), "{kinds:?}");
        // Real sampling works on this host (Linux) and is quiet
        // against its own fresh baseline.
        let mut real = StabilityMonitor::new(MonitorConfig::default());
        let report = real.check(1);
        #[cfg(target_os = "linux")]
        {
            assert!(report.sample.rss_bytes.unwrap() > 0);
            assert!(report.sample.fd_count.unwrap() > 0);
        }
        assert!(report.is_healthy());
        // VmRSS parsing.
        assert_eq!(
            parse_vmrss_bytes("Name:\tx\nVmRSS:\t  12345 kB\nVmSwap:\t0 kB\n"),
            Some(12345 * 1024)
        );
        assert_eq!(parse_vmrss_bytes("no rss here"), None);
    }

    #[test]
    fn heartbeat_roundtrip_and_atomic_write() {
        let dir = temp_dir("heartbeat");
        let path = dir.join("heartbeat.json");
        let hb = Heartbeat {
            step: 1234,
            loss: 2.5,
            tok_per_s: 18000.0,
            tokens_seen: 323_000_000,
            unix_time_secs: 1_700_000_000,
            pid: 42,
        };
        hb.write(&path).unwrap();
        let back = Heartbeat::read(&path).unwrap();
        assert_eq!(back.step, 1234);
        assert_eq!(back.loss, 2.5);
        assert_eq!(back.tok_per_s, 18000.0);
        assert_eq!(back.tokens_seen, 323_000_000);
        assert_eq!(back.unix_time_secs, 1_700_000_000);
        assert_eq!(back.pid, 42);
        // Non-finite loss serializes as null (strict-JSON safe)
        // and parses back as NaN.
        let nan_hb = Heartbeat {
            loss: f32::NAN,
            ..hb
        };
        assert!(nan_hb.to_json().contains("\"loss\": null"));
        assert!(Heartbeat::parse_json(&nan_hb.to_json()).unwrap().loss.is_nan());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn shutdown_flag_set_and_clear() {
        // Only this test touches the flag; trainers in other tests
        // do not honor it unless explicitly enabled, so parallel
        // test runs cannot interfere.
        clear_shutdown_request();
        assert!(!shutdown_requested());
        request_shutdown();
        assert!(shutdown_requested());
        clear_shutdown_request();
        assert!(!shutdown_requested());
    }

    #[test]
    fn config_validation() {
        assert!(StabilityConfig::default().validate().is_ok());
        let bad = StabilityConfig {
            checkpoint: CheckpointPolicy {
                keep_last: 0,
                ..CheckpointPolicy::default()
            },
            ..StabilityConfig::default()
        };
        assert!(bad.validate().is_err());
        let bad = StabilityConfig {
            guard: GuardConfig {
                max_consecutive_nonfinite: 0,
                ..GuardConfig::default()
            },
            ..StabilityConfig::default()
        };
        assert!(bad.validate().is_err());
    }
}
