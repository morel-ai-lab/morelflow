//! Token data loading for language-model training: datasets over a
//! flat token stream plus a random-window batch sampler.
//!
//! Semantics deliberately mirror the MoreL bakeoff trainer
//! (`morel-bakeoff/train.py`, the PyTorch reference this framework
//! replaces):
//!
//! - The corpus is one flat token stream (`train.bin` / `val.bin`,
//!   little-endian `uint16` in bakeoff). There is no document
//!   structure, no packing, no epoch.
//! - A batch row is a random window: start `ix ~ U[0, len-seq-1)`,
//!   `x = data[ix .. ix+seq]`, `y = data[ix+1 .. ix+seq+1]`
//!   (next-token targets, shifted by one). This is bakeoff's
//!   `get_batch` exactly: `torch.randint(len(data)-seq-1, (batch,))`.
//! - "Shuffle" therefore means random-window sampling with
//!   replacement, **not** an epoch shuffle: windows overlap, some
//!   tokens are seen many times, some never, and there is no epoch
//!   boundary. PyTorch `DataLoader(shuffle=True)` over fixed chunks
//!   is a different distribution and is intentionally not what this
//!   does (see `docs/TRAINING.md`).
//! - [`EpochSampler`] is the opt-in alternative: non-overlapping
//!   chunks shuffled per epoch (exact coverage, chunk-aligned
//!   windows). It is *not* bakeoff parity; see its docs for the
//!   audit of differences.
//! - Evaluation uses a separate sampler with a fixed seed (bakeoff:
//!   `torch.Generator().manual_seed(999)`, 20 batches), so val loss
//!   is measured on the same windows every time. See
//!   [`eval_sampler`] / [`DEFAULT_EVAL_SEED`].
//!
//! Differences from bakeoff, stated plainly:
//! - bakeoff memory-maps the `.bin` (`np.memmap`), so a multi-GB
//!   corpus costs page cache only. [`MmapTokens`] is the equivalent
//!   backend here: zero-dependency `mmap` via libc FFI on Unix
//!   (read-only, demand-paged; a 2.38B-token u16 corpus is a
//!   4.76 GB file whose pages fault in on use and stay reclaimable
//!   page cache, not private RAM). [`BinTokens`] remains the
//!   whole-file-into-RAM path (decoded `u32`s, 4 bytes/token, so
//!   2.38B tokens ≈ 9.5 GB) for small corpora and tests that want a
//!   `&[u32]` slice. On non-Unix targets `MmapTokens` falls back to
//!   reading the raw file bytes into RAM (still on-disk width, no
//!   `u32` expansion) and says so via
//!   [`MmapTokens::IS_MMAP_BACKED`] / [`MmapTokens::is_mmap_backed`].
//! - The RNG is splitmix64, not PyTorch's Philox/MT19937, so the
//!   exact window sequence for a given seed differs from bakeoff.
//!   The *distribution* and the checkpoint/resume contract (state is
//!   one `u64`, exported/restored exactly) are the same.

use std::path::Path;

use crate::error::{Error, Result};

/// Bakeoff's fixed validation seed (`manual_seed(999)`).
pub const DEFAULT_EVAL_SEED: u64 = 999;
/// Bakeoff's validation batch count.
pub const DEFAULT_EVAL_BATCHES: usize = 20;

// ---------------------------------------------------------------------
// RNG
// ---------------------------------------------------------------------

/// Splitmix64 PRNG: tiny, fast, fully determined by one `u64` of
/// state, which makes checkpointing the sampler trivial (save the
/// state, restore it, the window sequence continues bit-exactly).
///
/// Not cryptographic, not PyTorch-compatible — it only needs to pick
/// uniform window starts reproducibly.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }

    /// Current state, for checkpointing. Restoring it with
    /// [`SplitMix64::set_state`] continues the exact sequence.
    pub fn state(&self) -> u64 {
        self.state
    }

    pub fn set_state(&mut self, state: u64) {
        self.state = state;
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, n)`. Uses Lemire's multiply-high reduction
    /// with rejection of the (astronomically rare for our `n`) biased
    /// tail, so window starts are unbiased like `torch.randint`.
    /// Panics if `n == 0` (callers validate dataset length first).
    pub fn next_below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "next_below: n must be > 0");
        let mut x = self.next_u64();
        let mut m = (x as u128) * (n as u128);
        let mut lo = m as u64;
        if lo < n {
            let threshold = n.wrapping_neg() % n;
            while lo < threshold {
                x = self.next_u64();
                m = (x as u128) * (n as u128);
                lo = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

// ---------------------------------------------------------------------
// Datasets
// ---------------------------------------------------------------------

/// A flat token stream. Implementors only need random access by
/// index; batching/sampling lives in [`BatchSampler`].
pub trait TokenDataset {
    /// Number of tokens in the stream.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Token at `index`. Panics out of bounds, like slice indexing.
    fn token(&self, index: usize) -> u32;

    /// Copy `out.len()` tokens starting at `start` into `out`.
    /// Default is element-wise; slice-backed datasets override.
    fn copy_range(&self, start: usize, out: &mut [usize]) {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.token(start + i) as usize;
        }
    }

    /// Copy `out.len()` tokens starting at `start` into `out` as
    /// `u32` — the layout ROCm ids buffers upload, avoiding a
    /// `usize` intermediate plus conversion pass on the data path.
    /// Default is element-wise; slice-backed datasets override.
    fn copy_range_u32(&self, start: usize, out: &mut [u32]) {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.token(start + i);
        }
    }

    /// Largest token id in the stream, if the dataset knows it
    /// without a full scan. Used to catch vocab mismatches early
    /// (a `u16` corpus fed to a smaller-vocab model). `None` means
    /// "unknown, don't check".
    fn max_token(&self) -> Option<u32> {
        None
    }
}

/// In-memory token stream (`Vec<u32>`). The simple default for
/// tests, small corpora, and anything already tokenized in-process.
#[derive(Clone, Debug)]
pub struct MemoryTokens {
    tokens: Vec<u32>,
    max_token: Option<u32>,
}

impl MemoryTokens {
    pub fn new(tokens: Vec<u32>) -> Self {
        let max_token = tokens.iter().copied().max();
        MemoryTokens { tokens, max_token }
    }

    pub fn from_usize(tokens: &[usize]) -> Self {
        MemoryTokens::new(tokens.iter().map(|&t| t as u32).collect())
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

impl TokenDataset for MemoryTokens {
    fn len(&self) -> usize {
        self.tokens.len()
    }

    fn token(&self, index: usize) -> u32 {
        self.tokens[index]
    }

    fn copy_range(&self, start: usize, out: &mut [usize]) {
        let n = out.len();
        for (slot, &t) in out.iter_mut().zip(&self.tokens[start..start + n]) {
            *slot = t as usize;
        }
    }

    fn copy_range_u32(&self, start: usize, out: &mut [u32]) {
        let n = out.len();
        out.copy_from_slice(&self.tokens[start..start + n]);
    }

    fn max_token(&self) -> Option<u32> {
        self.max_token
    }
}

/// On-disk token width for [`BinTokens`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenDtype {
    /// Little-endian `uint16` — bakeoff's `train.bin` format
    /// (vocab must fit in 65536; MoreL's 32768 does).
    U16,
    /// Little-endian `uint32`, for vocabs above 65536.
    U32,
}

impl TokenDtype {
    pub fn bytes_per_token(&self) -> usize {
        match self {
            TokenDtype::U16 => 2,
            TokenDtype::U32 => 4,
        }
    }

    pub fn parse(s: &str) -> Result<TokenDtype> {
        match s {
            "u16" | "uint16" => Ok(TokenDtype::U16),
            "u32" | "uint32" => Ok(TokenDtype::U32),
            other => Err(Error::InvalidArgument(format!(
                "unknown token dtype '{other}' (expected u16 or u32)"
            ))),
        }
    }
}

/// A `.bin` token file (bakeoff `train.bin` / `val.bin` format),
/// read fully into memory at construction and decoded to `u32`s.
///
/// **Not a memmap** (bakeoff uses `np.memmap`): the decoded stream
/// costs 4 bytes/token of private RAM regardless of on-disk width.
/// Fine for corpora up to a few hundred M tokens on a normal host;
/// a 2.38B-token corpus needs ~9.5 GB. For large corpora use
/// [`MmapTokens`], which maps the file read-only and demand-pages
/// it (page cache only). `BinTokens` stays for small corpora and
/// callers that want the decoded `&[u32]` slice ([`BinTokens::tokens`]).
#[derive(Clone, Debug)]
pub struct BinTokens {
    tokens: Vec<u32>,
    max_token: Option<u32>,
    dtype: TokenDtype,
}

impl BinTokens {
    /// Read and decode `path`. Errors (never panics) on: unreadable
    /// file, file size not divisible by the token width, empty file.
    /// Whether the corpus is long enough for a given `seq` is
    /// checked by [`BatchSampler::new`] / the trainer, since `seq`
    /// is a training hyperparameter, not a file property.
    pub fn open(path: &Path, dtype: TokenDtype) -> Result<BinTokens> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Io(format!("BinTokens::open {}: {e}", path.display())))?;
        BinTokens::from_bytes(&bytes, dtype)
            .map_err(|e| match e {
                Error::InvalidArgument(m) => {
                    Error::InvalidArgument(format!("{}: {m}", path.display()))
                }
                other => other,
            })
    }

    /// Decode an in-memory little-endian byte buffer. Split out from
    /// [`BinTokens::open`] so the format logic is testable without
    /// touching the filesystem.
    pub fn from_bytes(bytes: &[u8], dtype: TokenDtype) -> Result<BinTokens> {
        let width = dtype.bytes_per_token();
        if bytes.is_empty() {
            return Err(Error::InvalidArgument(
                "token file is empty (0 tokens)".into(),
            ));
        }
        if bytes.len() % width != 0 {
            return Err(Error::InvalidArgument(format!(
                "token file size {} is not divisible by token width {width} \
                 (wrong --dtype, or truncated file?)",
                bytes.len()
            )));
        }
        let mut tokens = Vec::with_capacity(bytes.len() / width);
        let mut max_token = 0u32;
        match dtype {
            TokenDtype::U16 => {
                for c in bytes.chunks_exact(2) {
                    let t = u16::from_le_bytes([c[0], c[1]]) as u32;
                    max_token = max_token.max(t);
                    tokens.push(t);
                }
            }
            TokenDtype::U32 => {
                for c in bytes.chunks_exact(4) {
                    let t = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    max_token = max_token.max(t);
                    tokens.push(t);
                }
            }
        }
        Ok(BinTokens {
            tokens,
            max_token: Some(max_token),
            dtype,
        })
    }

    pub fn dtype(&self) -> TokenDtype {
        self.dtype
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

impl TokenDataset for BinTokens {
    fn len(&self) -> usize {
        self.tokens.len()
    }

    fn token(&self, index: usize) -> u32 {
        self.tokens[index]
    }

    fn copy_range(&self, start: usize, out: &mut [usize]) {
        let n = out.len();
        for (slot, &t) in out.iter_mut().zip(&self.tokens[start..start + n]) {
            *slot = t as usize;
        }
    }

    fn copy_range_u32(&self, start: usize, out: &mut [u32]) {
        let n = out.len();
        out.copy_from_slice(&self.tokens[start..start + n]);
    }

    fn max_token(&self) -> Option<u32> {
        self.max_token
    }
}

// ---------------------------------------------------------------------
// MmapTokens: zero-dependency read-only mmap of a .bin corpus
// ---------------------------------------------------------------------
//
// Hand-written `mmap`/`munmap`/`madvise` FFI (the crate has zero
// Rust dependencies on purpose; libc is already linked by std).
// Design choices, stated plainly:
//
// - `PROT_READ | MAP_PRIVATE`, deliberately not `MAP_SHARED`: we
//   never write through the mapping, so there is nothing to write
//   back; private file pages are clean and the kernel may drop
//   them under memory pressure and re-fault from disk — that is
//   the whole point (page cache, not private RAM). `MAP_SHARED`
//   would additionally guarantee visibility of concurrent file
//   writes, which a training corpus must not have anyway (see the
//   mutation contract below).
// - No `MAP_POPULATE`: it would fault the entire corpus in at
//   open, defeating demand paging. Open is O(1) in corpus size.
// - `madvise(MADV_RANDOM)` (best-effort, failure ignored): window
//   starts are uniform-random over the corpus, so kernel readahead
//   would mostly fault in pages no window touches and evict useful
//   ones. A seq2048 window is 4 KiB (u16) / 8 KiB (u32) — one or
//   two pages, fetched exactly.
// - RAII: `Drop` munmaps exactly once. The `File` is kept alive
//   alongside the mapping (closing it would not unmap, but holding
//   it keeps the fd/path relationship obvious and lets `open`
//   re-stat through the same handle).
// - Mutation contract (inherent to mmap, same as `np.memmap`):
//   the file must not be truncated or rewritten while mapped.
//   Truncation turns later accesses into `SIGBUS`, not an `Err` —
//   no userspace check can prevent that race. `open` validates
//   size/alignment up front and re-stats after mapping to catch a
//   file that changed *during* open; after that, treat the corpus
//   as immutable (write a new file and remap to change corpora).
// - `Send + Sync`: the mapping is read-only (`PROT_READ`), every
//   access is a shared read of bytes, there is no interior
//   mutability, and `munmap` runs only in `Drop` (`&mut self`
//   territory, exclusive). Sharing `&MmapTokens` across threads is
//   therefore exactly as sound as sharing `&[u8]` — which is what
//   `PrefetchSampler`'s `D: Sync` bound needs. (External mutation
//   of the file would break this, hence the contract above.)
// - Non-Unix fallback: the raw file bytes are read into a
//   `Vec<u8>` (on-disk width, no `u32` expansion — half the RAM
//   of `BinTokens` for u16, but still whole-file). This is
//   explicit in the API: `MmapTokens::IS_MMAP_BACKED` is `false`
//   there, and `is_mmap_backed()` reports it per instance.

#[cfg(unix)]
mod mmap_sys {
    use std::ffi::{c_int, c_void};

    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
    /// `MADV_RANDOM` is 1 on Linux, macOS and the BSDs; on other
    /// Unixes the madvise call is skipped entirely rather than
    /// guessing a value.
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    ))]
    pub const MADV_RANDOM: c_int = 1;

    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        #[cfg(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly"
        ))]
        pub fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
}

enum MmapBacking {
    #[cfg(unix)]
    Mapped {
        ptr: *const u8,
        byte_len: usize,
        // Held for the mapping's lifetime; see section notes.
        _file: std::fs::File,
    },
    #[cfg(not(unix))]
    Owned(Vec<u8>),
}

/// A `.bin` token file memory-mapped read-only (bakeoff's
/// `np.memmap` equivalent): zero-copy random-window sampling over
/// a corpus far larger than RAM. Pages fault in on first touch
/// and remain reclaimable page cache; private RAM is O(1) in
/// corpus size (batch buffers only). Same seed ⇒ bit-identical
/// batches to [`BinTokens`] over the same file, so switching
/// backends never changes the training window sequence.
///
/// On non-Unix targets this reads the raw file into RAM instead
/// (see [`MmapTokens::IS_MMAP_BACKED`]); the sampling semantics
/// are identical either way.
///
/// The file must not be truncated or modified while mapped
/// (truncation ⇒ `SIGBUS` on access, as with any mmap).
pub struct MmapTokens {
    backing: MmapBacking,
    len_tokens: usize,
    dtype: TokenDtype,
}

// SAFETY: read-only mapping, shared reads only, munmap only in
// Drop under exclusive ownership. See section notes above.
unsafe impl Send for MmapTokens {}
unsafe impl Sync for MmapTokens {}

impl std::fmt::Debug for MmapTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapTokens")
            .field("len_tokens", &self.len_tokens)
            .field("dtype", &self.dtype)
            .field("mmap_backed", &self.is_mmap_backed())
            .finish()
    }
}

impl MmapTokens {
    /// Whether this build actually memory-maps (`true` on Unix).
    /// `false` means [`MmapTokens::open`] reads the whole raw file
    /// into RAM — check this before assuming a multi-GB corpus is
    /// free on a non-Unix host.
    pub const IS_MMAP_BACKED: bool = cfg!(unix);

    /// Map `path` read-only. Errors (never panics) on: unreadable
    /// or non-regular file, empty file, file size not divisible by
    /// the token width (truncated file or wrong `--dtype`), file
    /// changing size during open, or `mmap` failure. Whether the
    /// corpus is long enough for a given `seq` is checked by
    /// [`BatchSampler::new`], as with [`BinTokens`].
    pub fn open(path: &Path, dtype: TokenDtype) -> Result<MmapTokens> {
        let file = std::fs::File::open(path)
            .map_err(|e| Error::Io(format!("MmapTokens::open {}: {e}", path.display())))?;
        let meta = file
            .metadata()
            .map_err(|e| Error::Io(format!("MmapTokens::open {}: {e}", path.display())))?;
        if !meta.is_file() {
            return Err(Error::InvalidArgument(format!(
                "{}: not a regular file",
                path.display()
            )));
        }
        let byte_len = validate_token_byte_len(meta.len(), dtype)
            .map_err(|m| Error::InvalidArgument(format!("{}: {m}", path.display())))?;
        let len_tokens = byte_len / dtype.bytes_per_token();

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: fd is a live regular file, len > 0 validated
            // above, PROT_READ/MAP_PRIVATE, offset 0. MAP_FAILED is
            // (void*)-1; null is also treated as failure defensively.
            let ptr = unsafe {
                mmap_sys::mmap(
                    std::ptr::null_mut(),
                    byte_len,
                    mmap_sys::PROT_READ,
                    mmap_sys::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr.is_null() || ptr as isize == -1 {
                let e = std::io::Error::last_os_error();
                return Err(Error::Io(format!(
                    "MmapTokens::open {}: mmap of {byte_len} bytes failed: {e}",
                    path.display()
                )));
            }
            // Catch truncation/growth racing the open: if the size
            // moved, the mapping may extend past EOF (SIGBUS bait).
            let size_now = file.metadata().map(|m| m.len()).unwrap_or(u64::MAX);
            if size_now != meta.len() {
                // SAFETY: ptr/byte_len are exactly the mapping just
                // created; nothing has read through it yet.
                unsafe { mmap_sys::munmap(ptr, byte_len) };
                return Err(Error::Io(format!(
                    "MmapTokens::open {}: file size changed during open \
                     ({} -> {size_now} bytes); corpus must be immutable",
                    path.display(),
                    meta.len()
                )));
            }
            // Best-effort: random windows, no readahead. Failure
            // only costs page-cache efficiency, never correctness.
            // SAFETY: ptr/byte_len describe the live mapping.
            #[cfg(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "freebsd",
                target_os = "netbsd",
                target_os = "openbsd",
                target_os = "dragonfly"
            ))]
            unsafe {
                mmap_sys::madvise(ptr, byte_len, mmap_sys::MADV_RANDOM);
            }
            Ok(MmapTokens {
                backing: MmapBacking::Mapped {
                    ptr: ptr as *const u8,
                    byte_len,
                    _file: file,
                },
                len_tokens,
                dtype,
            })
        }
        #[cfg(not(unix))]
        {
            // Whole-file fallback (raw bytes, no u32 expansion).
            // Re-validate the bytes actually read, in case the file
            // changed between metadata and read.
            let bytes = std::fs::read(path).map_err(|e| {
                Error::Io(format!("MmapTokens::open {}: {e}", path.display()))
            })?;
            let byte_len = validate_token_byte_len(bytes.len() as u64, dtype)
                .map_err(|m| Error::InvalidArgument(format!("{}: {m}", path.display())))?;
            debug_assert_eq!(byte_len, bytes.len());
            Ok(MmapTokens {
                backing: MmapBacking::Owned(bytes),
                len_tokens,
                dtype,
            })
        }
    }

    pub fn dtype(&self) -> TokenDtype {
        self.dtype
    }

    /// Mapped/read byte length of the corpus file.
    pub fn byte_len(&self) -> usize {
        self.len_tokens * self.dtype.bytes_per_token()
    }

    /// Per-instance form of [`MmapTokens::IS_MMAP_BACKED`].
    pub fn is_mmap_backed(&self) -> bool {
        match &self.backing {
            #[cfg(unix)]
            MmapBacking::Mapped { .. } => true,
            #[cfg(not(unix))]
            MmapBacking::Owned(_) => false,
        }
    }

    /// Raw little-endian corpus bytes. On Unix this is a view into
    /// the mapping (touching a page faults it in); it is never a
    /// copy. Prefer the `TokenDataset` methods unless you need
    /// bytes.
    pub fn as_bytes(&self) -> &[u8] {
        match &self.backing {
            #[cfg(unix)]
            MmapBacking::Mapped { ptr, byte_len, .. } => {
                // SAFETY: ptr/byte_len come from a successful mmap
                // of exactly byte_len bytes, validated against the
                // file size at open; the mapping outlives &self and
                // is PROT_READ, so shared byte reads are sound
                // under the immutability contract.
                unsafe { std::slice::from_raw_parts(*ptr, *byte_len) }
            }
            #[cfg(not(unix))]
            MmapBacking::Owned(bytes) => bytes,
        }
    }

    /// Token at `index`, or `None` out of bounds (checked form of
    /// [`TokenDataset::token`], which panics like slice indexing).
    pub fn try_token(&self, index: usize) -> Option<u32> {
        if index >= self.len_tokens {
            return None;
        }
        Some(decode_token(self.as_bytes(), self.dtype, index))
    }

    /// Checked [`TokenDataset::copy_range`]: out-of-bounds windows
    /// are an `Err`, never a panic or an out-of-mapping read.
    pub fn try_copy_range(&self, start: usize, out: &mut [usize]) -> Result<()> {
        let bytes = self.checked_window_bytes(start, out.len())?;
        match self.dtype {
            TokenDtype::U16 => {
                for (slot, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                    *slot = u16::from_le_bytes([c[0], c[1]]) as usize;
                }
            }
            TokenDtype::U32 => {
                for (slot, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                    *slot = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize;
                }
            }
        }
        Ok(())
    }

    /// Checked [`TokenDataset::copy_range_u32`].
    pub fn try_copy_range_u32(&self, start: usize, out: &mut [u32]) -> Result<()> {
        let bytes = self.checked_window_bytes(start, out.len())?;
        match self.dtype {
            TokenDtype::U16 => {
                for (slot, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                    *slot = u16::from_le_bytes([c[0], c[1]]) as u32;
                }
            }
            TokenDtype::U32 => {
                for (slot, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                    *slot = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
        }
        Ok(())
    }

    fn checked_window_bytes(&self, start: usize, count: usize) -> Result<&[u8]> {
        let end = start.checked_add(count).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "window start {start} + len {count} overflows"
            ))
        })?;
        if end > self.len_tokens {
            return Err(Error::InvalidArgument(format!(
                "window [{start}, {end}) out of bounds for {}-token corpus",
                self.len_tokens
            )));
        }
        let width = self.dtype.bytes_per_token();
        Ok(&self.as_bytes()[start * width..end * width])
    }

    /// Largest token id, by explicit full scan. This faults in
    /// every page of the corpus — that is why
    /// [`TokenDataset::max_token`] returns `None` for this backend
    /// instead of scanning at open. Call once at startup if a
    /// vocab check is worth a full pass (pages stay reclaimable).
    pub fn scan_max_token(&self) -> u32 {
        let bytes = self.as_bytes();
        match self.dtype {
            TokenDtype::U16 => bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
                .max()
                .unwrap_or(0),
            TokenDtype::U32 => bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .max()
                .unwrap_or(0),
        }
    }
}

#[cfg(unix)]
impl Drop for MmapTokens {
    fn drop(&mut self) {
        let MmapBacking::Mapped { ptr, byte_len, .. } = &self.backing;
        {
            // SAFETY: ptr/byte_len are exactly the mapping created
            // in open; Drop runs once, under exclusive ownership,
            // and no reference into the mapping can outlive &self.
            // A munmap failure here has no recovery path and no
            // observable effect beyond a leaked mapping at process
            // exit, so the return value is intentionally ignored.
            unsafe {
                mmap_sys::munmap(*ptr as *mut std::ffi::c_void, *byte_len);
            }
        }
    }
}

impl TokenDataset for MmapTokens {
    fn len(&self) -> usize {
        self.len_tokens
    }

    fn token(&self, index: usize) -> u32 {
        // Bounds-checked against len_tokens before any byte read,
        // so an out-of-range index panics (trait contract, like
        // slice indexing) instead of touching unmapped memory.
        assert!(
            index < self.len_tokens,
            "MmapTokens::token index {index} out of bounds (len {})",
            self.len_tokens
        );
        decode_token(self.as_bytes(), self.dtype, index)
    }

    fn copy_range(&self, start: usize, out: &mut [usize]) {
        self.try_copy_range(start, out)
            .expect("MmapTokens::copy_range window out of bounds");
    }

    fn copy_range_u32(&self, start: usize, out: &mut [u32]) {
        self.try_copy_range_u32(start, out)
            .expect("MmapTokens::copy_range_u32 window out of bounds");
    }

    fn max_token(&self) -> Option<u32> {
        // Unknown without faulting in the whole corpus; see
        // scan_max_token for the explicit opt-in.
        None
    }
}

/// Validate a corpus byte length against the token width; returns
/// it as `usize`. Shared by both `MmapTokens::open` paths.
fn validate_token_byte_len(byte_len: u64, dtype: TokenDtype) -> std::result::Result<usize, String> {
    let width = dtype.bytes_per_token() as u64;
    if byte_len == 0 {
        return Err("token file is empty (0 tokens)".into());
    }
    if byte_len % width != 0 {
        return Err(format!(
            "token file size {byte_len} is not divisible by token width {width} \
             (wrong --dtype, or truncated file?)"
        ));
    }
    usize::try_from(byte_len)
        .map_err(|_| format!("token file size {byte_len} does not fit usize"))
}

/// Decode token `index` from little-endian `bytes`. Caller must
/// have bounds-checked `index` (slice indexing re-checks anyway,
/// so a bug panics rather than reading out of the mapping).
fn decode_token(bytes: &[u8], dtype: TokenDtype, index: usize) -> u32 {
    match dtype {
        TokenDtype::U16 => {
            let c = &bytes[index * 2..index * 2 + 2];
            u16::from_le_bytes([c[0], c[1]]) as u32
        }
        TokenDtype::U32 => {
            let c = &bytes[index * 4..index * 4 + 4];
            u32::from_le_bytes([c[0], c[1], c[2], c[3]])
        }
    }
}

/// Deterministic synthetic token stream for smoke tests and the
/// `train_morel` example: a repeating arithmetic pattern
/// `token[i] = (i * step + seed_offset) % vocab` with a period
/// structure a tiny model can actually learn (next token is a
/// function of the current one), so loss visibly drops within tens
/// of steps on CPU. **Not real data** — never use it to judge model
/// quality; it exists to prove the training loop learns at all.
///
/// Generated on the fly (no storage), so `len` can be huge.
#[derive(Clone, Debug)]
pub struct SyntheticTokens {
    len: usize,
    vocab: u32,
    step: u32,
    offset: u32,
}

impl SyntheticTokens {
    /// `len` tokens over `vocab` ids. `seed` shifts the pattern so
    /// different seeds give different (equally learnable) streams.
    pub fn new(len: usize, vocab: u32, seed: u64) -> SyntheticTokens {
        assert!(vocab >= 2, "SyntheticTokens: vocab must be >= 2");
        // Step coprime-ish to typical vocabs so the pattern cycles
        // through many ids before repeating: token[i+1] = token[i] +
        // step (mod vocab), a deterministic next-token rule.
        let step = 7 % vocab;
        let step = if step == 0 { 1 } else { step };
        SyntheticTokens {
            len,
            vocab,
            step,
            offset: (seed % vocab as u64) as u32,
        }
    }

    pub fn vocab(&self) -> u32 {
        self.vocab
    }
}

impl TokenDataset for SyntheticTokens {
    fn len(&self) -> usize {
        self.len
    }

    fn token(&self, index: usize) -> u32 {
        ((index as u64 * self.step as u64 + self.offset as u64) % self.vocab as u64) as u32
    }

    fn max_token(&self) -> Option<u32> {
        Some(self.vocab - 1)
    }
}

// ---------------------------------------------------------------------
// Sampler
// ---------------------------------------------------------------------

/// Random-window batch sampler over a [`TokenDataset`]: bakeoff's
/// `get_batch`, with a checkpointable splitmix64 RNG.
///
/// Each row draws an independent start `ix ~ U[0, len-seq-1)` —
/// note the strict upper bound, copied from bakeoff
/// (`torch.randint(len(data)-seq-1, ...)`): the last legal window
/// starts at `len-seq-2`, so the final token of the corpus is never
/// a target. That off-by-one is bakeoff's, kept for parity.
pub struct BatchSampler<'a, D: ?Sized + TokenDataset> {
    data: &'a D,
    rng: SplitMix64,
}

impl<'a, D: ?Sized + TokenDataset> BatchSampler<'a, D> {
    /// Errors if the dataset cannot supply even one window of length
    /// `seq` (needs `len >= seq + 2` under bakeoff's bound:
    /// `len - seq - 1 >= 1`).
    pub fn new(data: &'a D, seq: usize, seed: u64) -> Result<BatchSampler<'a, D>> {
        check_window_fits(data.len(), seq)?;
        Ok(BatchSampler {
            data,
            rng: SplitMix64::new(seed),
        })
    }

    pub fn dataset(&self) -> &'a D {
        self.data
    }

    /// RNG state for checkpointing (see [`SplitMix64::state`]).
    pub fn rng_state(&self) -> u64 {
        self.rng.state()
    }

    pub fn set_rng_state(&mut self, state: u64) {
        self.rng.set_state(state);
    }

    /// Draw one batch: `(x, y)`, each row-major `[micro_batch, seq]`,
    /// `y` = `x` shifted one token later in the stream.
    ///
    /// Panics if `micro_batch == 0`, `seq == 0`, or the dataset is
    /// too short for `seq` — these are programming errors the
    /// trainer validates up front (`TrainConfig::validate` +
    /// [`BatchSampler::new`]); use [`BatchSampler::try_next_batch`]
    /// where an `Err` is preferred.
    pub fn next_batch(&mut self, micro_batch: usize, seq: usize) -> (Vec<usize>, Vec<usize>) {
        self.try_next_batch(micro_batch, seq)
            .expect("next_batch: invalid batch shape for dataset")
    }

    pub fn try_next_batch(
        &mut self,
        micro_batch: usize,
        seq: usize,
    ) -> Result<(Vec<usize>, Vec<usize>)> {
        if micro_batch == 0 {
            return Err(Error::InvalidArgument(
                "next_batch: micro_batch must be >= 1".into(),
            ));
        }
        if seq == 0 {
            return Err(Error::InvalidArgument(
                "next_batch: seq must be >= 1".into(),
            ));
        }
        check_window_fits(self.data.len(), seq)?;
        // bakeoff: ix ~ randint(len - seq - 1)  =>  [0, len-seq-1)
        let span = (self.data.len() - seq - 1) as u64;
        let mut x = vec![0usize; micro_batch * seq];
        let mut y = vec![0usize; micro_batch * seq];
        for row in 0..micro_batch {
            let ix = self.rng.next_below(span) as usize;
            self.data
                .copy_range(ix, &mut x[row * seq..(row + 1) * seq]);
            self.data
                .copy_range(ix + 1, &mut y[row * seq..(row + 1) * seq]);
        }
        Ok((x, y))
    }
}

/// Shared length check: a window needs `seq` inputs + 1 shifted
/// target, and bakeoff's `randint(len-seq-1)` needs the bound >= 1.
pub fn check_window_fits(data_len: usize, seq: usize) -> Result<()> {
    if seq == 0 {
        return Err(Error::InvalidArgument("seq must be >= 1".into()));
    }
    if data_len < seq + 2 {
        return Err(Error::InvalidArgument(format!(
            "dataset too short: {data_len} tokens cannot supply a seq={seq} \
             window (need at least {} tokens: seq inputs + 1 target + \
             bakeoff's randint bound)",
            seq + 2
        )));
    }
    Ok(())
}

/// A fresh sampler for evaluation: fixed seed (bakeoff 999),
/// independent of the training sampler, so every eval measures the
/// same windows and never perturbs training randomness.
pub fn eval_sampler<'a, D: ?Sized + TokenDataset>(
    data: &'a D,
    seq: usize,
    seed: u64,
) -> Result<BatchSampler<'a, D>> {
    BatchSampler::new(data, seq, seed)
}

// ---------------------------------------------------------------------
// Epoch-shuffle sampling (alternative to random windows)
// ---------------------------------------------------------------------

/// How training batches are drawn. The default is bakeoff parity;
/// epoch mode is an explicit opt-in with different semantics (see
/// [`EpochSampler`]). The two are *not* interchangeable mid-run:
/// checkpoint sampler state is only meaningful within one mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SamplingMode {
    /// Bakeoff `get_batch`: independent random windows with
    /// replacement, no epoch boundary ([`BatchSampler`]).
    #[default]
    RandomWindow,
    /// Non-overlapping chunks shuffled once per epoch
    /// ([`EpochSampler`]): every chunk seen exactly once per epoch.
    EpochShuffle,
}

/// Epoch-shuffle sampler: the corpus is cut into non-overlapping
/// chunks of `seq + 1` tokens (chunk `k` starts at `k*(seq+1)`;
/// `x` = first `seq`, `y` = shifted by one, so the target of the
/// last position is the chunk's final token). Each epoch the chunk
/// order is Fisher-Yates shuffled (splitmix64 seeded from
/// `seed ^ epoch * phi`, so the permutation is regenerable from
/// `(seed, epoch)` alone and checkpoint state is just
/// `(epoch, cursor)`), then consumed row by row; a batch that
/// straddles the epoch boundary is filled from the next epoch's
/// fresh shuffle (no dropped partial batch, micro-batch shape is
/// constant).
///
/// Differences from [`BatchSampler`] / bakeoff, stated plainly:
/// - Coverage: every chunk exactly once per epoch; random windows
///   overlap and leave some tokens unseen for arbitrarily long.
/// - Windows are chunk-aligned: a token's context never crosses a
///   chunk boundary, and the tail remainder (`len % (seq+1)`
///   tokens, < seq+1) is never used. Random windows start anywhere.
/// - This is therefore *not* bakeoff parity. It exists for runs
///   that want epoch semantics (exact epoch counts, no-repeat
///   guarantees, clean DDP sharding); the 0.3B bakeoff-parity path
///   stays `RandomWindow`.
///
/// DDP sharding: `with_shard(rank, world)` takes permuted positions
/// `p % world == rank`, so ranks consume disjoint chunk sets whose
/// union is the epoch (positions rotate each epoch because the
/// permutation changes). All ranks must use the same seed/seq.
///
/// Memory: the permutation is one `u32` per chunk (2.38B tokens at
/// seq 2048 => ~1.16M chunks => ~4.6 MB).
pub struct EpochSampler<'a, D: ?Sized + TokenDataset> {
    data: &'a D,
    seq: usize,
    seed: u64,
    rank: usize,
    world: usize,
    epoch: u64,
    /// Rows already consumed from this epoch's shard sequence.
    cursor: usize,
    perm: Vec<u32>,
}

impl<'a, D: ?Sized + TokenDataset> EpochSampler<'a, D> {
    pub fn new(data: &'a D, seq: usize, seed: u64) -> Result<EpochSampler<'a, D>> {
        EpochSampler::with_shard(data, seq, seed, 0, 1)
    }

    pub fn with_shard(
        data: &'a D,
        seq: usize,
        seed: u64,
        rank: usize,
        world: usize,
    ) -> Result<EpochSampler<'a, D>> {
        if seq == 0 {
            return Err(Error::InvalidArgument("EpochSampler: seq must be >= 1".into()));
        }
        if world == 0 || rank >= world {
            return Err(Error::InvalidArgument(format!(
                "EpochSampler: rank {rank} / world {world} invalid"
            )));
        }
        let n_chunks = data.len() / (seq + 1);
        if n_chunks < world {
            return Err(Error::InvalidArgument(format!(
                "EpochSampler: {} tokens at seq {seq} give {n_chunks} chunks, \
                 fewer than world {world} (some rank would starve)",
                data.len()
            )));
        }
        if n_chunks > u32::MAX as usize {
            return Err(Error::InvalidArgument(format!(
                "EpochSampler: {n_chunks} chunks exceed u32 permutation"
            )));
        }
        let mut s = EpochSampler {
            data,
            seq,
            seed,
            rank,
            world,
            epoch: 0,
            cursor: 0,
            perm: Vec::new(),
        };
        s.regenerate_perm();
        Ok(s)
    }

    fn regenerate_perm(&mut self) {
        let n = self.num_chunks();
        self.perm = (0..n as u32).collect();
        let mut rng = SplitMix64::new(
            self.seed ^ self.epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        // Fisher-Yates, descending.
        for i in (1..n).rev() {
            let j = rng.next_below((i + 1) as u64) as usize;
            self.perm.swap(i, j);
        }
    }

    pub fn dataset(&self) -> &'a D {
        self.data
    }

    /// Total non-overlapping chunks in the corpus.
    pub fn num_chunks(&self) -> usize {
        self.data.len() / (self.seq + 1)
    }

    /// Rows this rank consumes per epoch.
    pub fn rows_per_epoch(&self) -> usize {
        // Positions p in [0, n_chunks) with p % world == rank.
        let n = self.num_chunks();
        n / self.world + usize::from(self.rank < n % self.world)
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Checkpoint state packed in one `u64` (`epoch << 32 | cursor`),
    /// the same width as [`BatchSampler::rng_state`] so MFCK carries
    /// either mode in the same field. The permutation itself is
    /// regenerated from `(seed, epoch)` on restore.
    pub fn state(&self) -> u64 {
        debug_assert!(self.epoch < (1u64 << 32) && (self.cursor as u64) < (1u64 << 32));
        (self.epoch << 32) | (self.cursor as u64)
    }

    pub fn set_state(&mut self, state: u64) {
        self.epoch = state >> 32;
        self.cursor = (state & 0xFFFF_FFFF) as usize;
        self.regenerate_perm();
        // A cursor at/past the shard length means the checkpoint was
        // taken exactly at an epoch boundary (or is corrupt for this
        // shard shape); normalize to the next epoch rather than
        // indexing past the permutation.
        if self.cursor >= self.rows_per_epoch() {
            self.epoch += 1;
            self.cursor = 0;
            self.regenerate_perm();
        }
    }

    /// Next chunk start offset for this rank, advancing cursor and
    /// rolling the epoch (with reshuffle) when the shard is spent.
    fn next_chunk_start(&mut self) -> usize {
        if self.cursor >= self.rows_per_epoch() {
            self.epoch += 1;
            self.cursor = 0;
            self.regenerate_perm();
        }
        let pos = self.cursor * self.world + self.rank;
        self.cursor += 1;
        self.perm[pos] as usize * (self.seq + 1)
    }

    pub fn try_next_batch(
        &mut self,
        micro_batch: usize,
        seq: usize,
    ) -> Result<(Vec<usize>, Vec<usize>)> {
        if micro_batch == 0 {
            return Err(Error::InvalidArgument(
                "EpochSampler: micro_batch must be >= 1".into(),
            ));
        }
        if seq != self.seq {
            return Err(Error::InvalidArgument(format!(
                "EpochSampler: constructed for seq {}, batch asked seq {seq} \
                 (chunking is fixed at construction)",
                self.seq
            )));
        }
        let mut x = vec![0usize; micro_batch * seq];
        let mut y = vec![0usize; micro_batch * seq];
        for row in 0..micro_batch {
            let start = self.next_chunk_start();
            self.data
                .copy_range(start, &mut x[row * seq..(row + 1) * seq]);
            self.data
                .copy_range(start + 1, &mut y[row * seq..(row + 1) * seq]);
        }
        Ok((x, y))
    }

    pub fn next_batch(&mut self, micro_batch: usize, seq: usize) -> (Vec<usize>, Vec<usize>) {
        self.try_next_batch(micro_batch, seq)
            .expect("EpochSampler: invalid batch shape")
    }
}


// ---------------------------------------------------------------------
// Prefetch: host sampling overlapped with device compute
// ---------------------------------------------------------------------
//
// At the 30k tok/s target a micro-batch (mb8 x seq2048 = 16,384
// tokens) gets ~546 ms of device time; host sampling of one batch is
// three orders of magnitude below that (measured numbers in the
// ignored `bench_sampling_cost` test / BENCHMARK.md). Prefetch is
// therefore not about hiding a large cost today — it is about (a)
// never letting a page fault / scheduler hiccup in sampling stall a
// step, (b) producing the *next* batch early enough that its ids can
// be pre-uploaded into a persistent device buffer while the current
// micro-batch computes (the HIP Graph capture prerequisite), and
// (c) keeping the exact synchronous window sequence: prefetching
// must not change which windows training sees, in which order, or
// what a checkpoint resumes from. That last point drives the design:
//
// - One worker thread owns a `BatchSampler` seeded from the
//   caller's RNG state and draws batches in order into a bounded
//   channel (`depth` batches; 2 = double buffering).
// - Every batch carries `rng_state_before`, the sampler state that
//   produced it. `checkpoint_state()` is the `rng_state_before` of
//   the next unconsumed batch, so a checkpoint taken mid-prefetch
//   resumes at exactly that batch. `stop()` returns the same value
//   for the first unconsumed batch (or the worker's final state if
//   the queue was fully consumed), so stopping and restarting
//   prefetch is indistinguishable from synchronous sampling.
// - The worker is a scoped thread borrowing the dataset
//   (`D: Sync`); no `Arc` or `'static` bound leaks into `Trainer`.
// - Stop/drop never hang: the worker sends with a timeout and
//   checks the stop flag, the consumer drains until the worker's
//   terminal message, and a worker panic surfaces as a channel
//   disconnect -> `Err`, not a deadlock.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, TrySendError};
use std::sync::Arc;
use std::time::Duration;

/// One sampled micro-batch plus the sampler RNG state that produced
/// it (see the section notes on checkpoint exactness).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefetchedBatch {
    /// Input ids, row-major `[micro_batch, seq]`.
    pub x: Vec<usize>,
    /// Next-token targets, same shape, shifted one token later.
    pub y: Vec<usize>,
    /// `BatchSampler::rng_state()` before this batch was drawn.
    /// Restoring it replays this batch first.
    pub rng_state_before: u64,
}

impl PrefetchedBatch {
    /// Convert ids/targets to the `u32` layout the ROCm embedding /
    /// cross-entropy kernels upload (`DeviceBufferU32`). Errors if
    /// an id does not fit `u32` (vocab mismatch upstream).
    pub fn ids_u32(&self) -> Result<(Vec<u32>, Vec<u32>)> {
        Ok((usize_slice_to_u32(&self.x)?, usize_slice_to_u32(&self.y)?))
    }
}

/// `&[usize]` token ids -> `Vec<u32>`, erroring on overflow instead
/// of truncating silently.
pub fn usize_slice_to_u32(ids: &[usize]) -> Result<Vec<u32>> {
    ids.iter()
        .map(|&id| {
            u32::try_from(id).map_err(|_| {
                Error::InvalidArgument(format!("token id {id} does not fit u32"))
            })
        })
        .collect()
}

enum PrefetchMsg {
    Batch(PrefetchedBatch),
    /// Worker exited cleanly (stop requested); carries the sampler
    /// state after the last batch it sent.
    Done { rng_state: u64 },
    Failed(String),
}

/// Double-buffered batch prefetcher. See the section notes.
///
/// Construct with [`PrefetchSampler::spawn`] inside
/// `std::thread::scope`; consume with
/// [`PrefetchSampler::next_batch`]; finish with
/// [`PrefetchSampler::stop`] to recover the exact resume RNG state
/// (dropping without `stop` also shuts the worker down cleanly, it
/// just discards the resume state).
pub struct PrefetchSampler<'scope> {
    rx: Receiver<PrefetchMsg>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::ScopedJoinHandle<'scope, ()>>,
    pending: VecDeque<PrefetchedBatch>,
    /// Worker finished and queue drained: sampler state after the
    /// last batch ever drawn.
    finished_state: Option<u64>,
    failure: Option<String>,
    depth: usize,
}

impl<'scope> PrefetchSampler<'scope> {
    /// Spawn the sampling worker. `rng_state` is a
    /// `BatchSampler::rng_state()` value: the first prefetched
    /// batch is exactly the batch synchronous sampling would draw
    /// next from that state. `depth` bounds queued batches
    /// (2 = double buffer; the worker blocks beyond that, so host
    /// memory is `depth + 1` batches).
    pub fn spawn<'env, D>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        data: &'env D,
        seq: usize,
        rng_state: u64,
        micro_batch: usize,
        depth: usize,
    ) -> Result<PrefetchSampler<'scope>>
    where
        D: TokenDataset + Sync,
    {
        if depth == 0 {
            return Err(Error::InvalidArgument(
                "PrefetchSampler: depth must be >= 1".into(),
            ));
        }
        if micro_batch == 0 {
            return Err(Error::InvalidArgument(
                "PrefetchSampler: micro_batch must be >= 1".into(),
            ));
        }
        check_window_fits(data.len(), seq)?;
        let (tx, rx) = sync_channel::<PrefetchMsg>(depth);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let handle = scope.spawn(move || {
            let mut sampler = match BatchSampler::new(data, seq, 0) {
                Ok(s) => s,
                Err(e) => {
                    let _ = tx.send(PrefetchMsg::Failed(e.to_string()));
                    return;
                }
            };
            sampler.set_rng_state(rng_state);
            // Send with stop checks so a full channel can never
            // wedge shutdown. Returns false when the consumer is
            // gone or stop was requested mid-send (the batch is
            // then unconsumed; the caller reports its
            // rng_state_before via Done).
            // (SyncSender::send_timeout is still unstable, hence
            // try_send + short sleep; the poll interval is three
            // orders below a micro-batch's device time.)
            fn send_or_stop(
                tx: &std::sync::mpsc::SyncSender<PrefetchMsg>,
                stop: &AtomicBool,
                mut msg: PrefetchMsg,
            ) -> bool {
                loop {
                    match tx.try_send(msg) {
                        Ok(()) => return true,
                        Err(TrySendError::Full(m)) => {
                            msg = m;
                            if stop.load(Ordering::Relaxed) {
                                return false;
                            }
                            std::thread::sleep(Duration::from_micros(500));
                        }
                        Err(TrySendError::Disconnected(_)) => return false,
                    }
                }
            }
            loop {
                if worker_stop.load(Ordering::Relaxed) {
                    let _ = send_or_stop(
                        &tx,
                        &worker_stop,
                        PrefetchMsg::Done {
                            rng_state: sampler.rng_state(),
                        },
                    );
                    return;
                }
                let rng_state_before = sampler.rng_state();
                match sampler.try_next_batch(micro_batch, seq) {
                    Ok((x, y)) => {
                        let batch = PrefetchedBatch {
                            x,
                            y,
                            rng_state_before,
                        };
                        if !send_or_stop(&tx, &worker_stop, PrefetchMsg::Batch(batch)) {
                            // Stopped (or consumer gone) with this
                            // batch unsent: it is the first
                            // unconsumed batch, so Done must carry
                            // its rng_state_before, not the advanced
                            // sampler state. If the consumer is gone
                            // this send just fails, harmlessly.
                            let mut done = PrefetchMsg::Done {
                                rng_state: rng_state_before,
                            };
                            for _ in 0..10_000 {
                                match tx.try_send(done) {
                                    Ok(()) => break,
                                    Err(TrySendError::Full(m)) => {
                                        done = m;
                                        std::thread::sleep(Duration::from_micros(500));
                                    }
                                    Err(TrySendError::Disconnected(_)) => break,
                                }
                            }
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(PrefetchMsg::Failed(e.to_string()));
                        return;
                    }
                }
            }
        });
        Ok(PrefetchSampler {
            rx,
            stop,
            handle: Some(handle),
            pending: VecDeque::new(),
            finished_state: None,
            failure: None,
            depth,
        })
    }

    /// Channel depth (queued-batch bound) this prefetcher was
    /// spawned with.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Receive one message into `pending`/`finished_state`/
    /// `failure`. `Ok(true)` = a batch is now pending.
    fn pump_one(&mut self) -> Result<bool> {
        if !self.pending.is_empty() {
            return Ok(true);
        }
        if let Some(msg) = &self.failure {
            return Err(Error::InvalidArgument(format!(
                "prefetch worker failed: {msg}"
            )));
        }
        if self.finished_state.is_some() {
            return Ok(false);
        }
        match self.rx.recv() {
            Ok(PrefetchMsg::Batch(b)) => {
                self.pending.push_back(b);
                Ok(true)
            }
            Ok(PrefetchMsg::Done { rng_state }) => {
                self.finished_state = Some(rng_state);
                Ok(false)
            }
            Ok(PrefetchMsg::Failed(msg)) => {
                self.failure = Some(msg.clone());
                Err(Error::InvalidArgument(format!(
                    "prefetch worker failed: {msg}"
                )))
            }
            Err(_) => {
                // Channel disconnected without a terminal message:
                // the worker panicked. Surface it, never hang.
                let msg = "prefetch worker disconnected (panicked?)".to_string();
                self.failure = Some(msg.clone());
                Err(Error::InvalidArgument(msg))
            }
        }
    }

    /// Next batch, blocking until the worker produces one. Batches
    /// arrive in exactly synchronous-sampling order.
    pub fn next_batch(&mut self) -> Result<PrefetchedBatch> {
        if self.pump_one()? {
            Ok(self.pending.pop_front().expect("pump_one queued a batch"))
        } else {
            Err(Error::InvalidArgument(
                "prefetch exhausted: worker stopped before this batch".into(),
            ))
        }
    }

    /// RNG state a checkpoint must save right now: restoring it
    /// replays the next unconsumed batch first, whether that batch
    /// is already queued, still in the channel, or not yet drawn.
    /// Blocks only until one batch is peeked (or the worker ends).
    pub fn checkpoint_state(&mut self) -> Result<u64> {
        if self.pump_one()? {
            Ok(self
                .pending
                .front()
                .expect("pump_one queued a batch")
                .rng_state_before)
        } else {
            // Worker done, queue drained: resume after the last
            // drawn batch.
            Ok(self.finished_state.expect("pump_one set finished_state"))
        }
    }

    /// Stop the worker and return the exact resume RNG state: the
    /// `rng_state_before` of the first unconsumed batch, or the
    /// worker's final state if every drawn batch was consumed.
    /// Setting a `BatchSampler` to the returned state continues the
    /// identical window sequence.
    pub fn stop(mut self) -> Result<u64> {
        self.stop.store(true, Ordering::Relaxed);
        let mut first_unconsumed = self.pending.front().map(|b| b.rng_state_before);
        let mut done_state = self.finished_state;
        let mut failure = self.failure.clone();
        // Drain until the terminal message; draining also unblocks
        // a worker waiting to send into a full channel.
        while done_state.is_none() && failure.is_none() {
            match self.rx.recv_timeout(Duration::from_secs(30)) {
                Ok(PrefetchMsg::Batch(b)) => {
                    if first_unconsumed.is_none() {
                        first_unconsumed = Some(b.rng_state_before);
                    }
                }
                Ok(PrefetchMsg::Done { rng_state }) => done_state = Some(rng_state),
                Ok(PrefetchMsg::Failed(msg)) => failure = Some(msg),
                Err(RecvTimeoutError::Timeout) => {
                    return Err(Error::InvalidArgument(
                        "prefetch worker did not stop within 30s".into(),
                    ));
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        if let Some(state) = first_unconsumed {
            return Ok(state);
        }
        if let Some(state) = done_state {
            return Ok(state);
        }
        Err(Error::InvalidArgument(format!(
            "prefetch worker failed: {}",
            failure.unwrap_or_else(|| "disconnected without a state".into())
        )))
    }
}

impl Drop for PrefetchSampler<'_> {
    fn drop(&mut self) {
        if self.handle.is_none() {
            return; // stop() already joined the worker.
        }
        self.stop.store(true, Ordering::Relaxed);
        // Drain so a worker blocked on a full channel can deliver
        // its terminal message and exit; bounded so Drop can never
        // hang the process even if the worker wedged.
        loop {
            match self.rx.recv_timeout(Duration::from_secs(5)) {
                Ok(PrefetchMsg::Done { .. }) | Ok(PrefetchMsg::Failed(_)) => break,
                Ok(PrefetchMsg::Batch(_)) => continue,
                Err(_) => break,
            }
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------
// Ids pre-upload interface (HIP Graph prerequisite)
// ---------------------------------------------------------------------
//
// Whole-step HIP Graph capture is blocked on ids/targets being
// uploaded from host slices per micro-batch (see src/rocm.rs stream
// notes): a captured graph needs stable device addresses, so ids
// must land in persistent device buffers *before* capture/replay,
// ideally double-buffered so batch N+1 uploads while batch N
// computes. This trait is that seam, defined here so the data path
// does not depend on the ROCm feature:
//
// - `preupload(slot, x, y)` copies one batch's ids/targets into
//   persistent slot `slot` (0/1) and returns a handle the compute
//   side consumes. Implementations must keep slot addresses stable
//   across calls of the same shape.
// - [`DoubleBufferUploader`] alternates slots so the caller never
//   overwrites the slot the device may still be reading (the caller
//   still owns stream ordering: upload of slot s must be ordered
//   after the last kernel that read slot s).
// - [`HostIdsUploader`] is the pageable host implementation (tests,
//   CPU path, and the fallback until pinned memory exists).
// - With `--features rocm`, [`RocmIdsUploader`] implements it over
//   persistent `DeviceBufferU32` slots using the existing public
//   rocm API. Its copy is still the synchronous pageable
//   `hipMemcpy` in `copy_from_host` — pinned staging + async copy
//   needs a rocm-side API that does not exist yet (see
//   [`PinnedStaging`] for the exact signature requested).

/// Pre-upload one batch's ids/targets into a persistent slot.
pub trait IdsUploader {
    /// What the compute side needs to consume the uploaded batch
    /// (device pointers / buffer references / host slices).
    type Handle;

    /// Copy `x`/`y` (row-major `[micro_batch, seq]` ids) into
    /// persistent slot `slot`. Same-shape calls must reuse the same
    /// storage (stable addresses for graph capture).
    fn preupload(&mut self, slot: usize, x: &[usize], y: &[usize]) -> Result<Self::Handle>;
}

/// Alternates slots 0/1 over an [`IdsUploader`] so consecutive
/// batches never share a slot.
pub struct DoubleBufferUploader<U: IdsUploader> {
    inner: U,
    next_slot: usize,
    uploads: u64,
}

impl<U: IdsUploader> DoubleBufferUploader<U> {
    pub fn new(inner: U) -> Self {
        DoubleBufferUploader {
            inner,
            next_slot: 0,
            uploads: 0,
        }
    }

    pub fn inner(&self) -> &U {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut U {
        &mut self.inner
    }

    /// Slot the next upload will use.
    pub fn next_slot(&self) -> usize {
        self.next_slot
    }

    pub fn uploads(&self) -> u64 {
        self.uploads
    }

    /// Pre-upload into the next slot and flip.
    pub fn preupload_next(&mut self, x: &[usize], y: &[usize]) -> Result<U::Handle> {
        let slot = self.next_slot;
        let handle = self.inner.preupload(slot, x, y)?;
        self.next_slot = 1 - slot;
        self.uploads += 1;
        Ok(handle)
    }
}

/// Handle from [`HostIdsUploader`]: slot + stable host pointers.
#[derive(Clone, Copy, Debug)]
pub struct HostIdsHandle {
    pub slot: usize,
    pub ids: *const u32,
    pub targets: *const u32,
    pub len: usize,
}

/// Pageable host-memory uploader: two persistent `Vec<u32>` slots,
/// converted from `usize` ids on upload. This is the CPU/test
/// implementation and the shape the ROCm one mirrors.
#[derive(Default)]
pub struct HostIdsUploader {
    slots: [(Vec<u32>, Vec<u32>); 2],
}

impl HostIdsUploader {
    pub fn new() -> Self {
        HostIdsUploader::default()
    }

    /// Current contents of a slot (ids, targets).
    pub fn slot(&self, slot: usize) -> (&[u32], &[u32]) {
        let (ids, targets) = &self.slots[slot % 2];
        (ids, targets)
    }
}

impl IdsUploader for HostIdsUploader {
    type Handle = HostIdsHandle;

    fn preupload(&mut self, slot: usize, x: &[usize], y: &[usize]) -> Result<HostIdsHandle> {
        if x.len() != y.len() {
            return Err(Error::InvalidArgument(format!(
                "preupload: x len {} != y len {}",
                x.len(),
                y.len()
            )));
        }
        let slot = slot % 2;
        let (ids, targets) = &mut self.slots[slot];
        // Reuse capacity; contents replaced wholesale. (Address
        // stability across same-shape calls holds once capacity is
        // warm, which is the graph-capture warmup contract.)
        ids.clear();
        targets.clear();
        for &id in x {
            ids.push(u32::try_from(id).map_err(|_| {
                Error::InvalidArgument(format!("token id {id} does not fit u32"))
            })?);
        }
        for &id in y {
            targets.push(u32::try_from(id).map_err(|_| {
                Error::InvalidArgument(format!("token id {id} does not fit u32"))
            })?);
        }
        Ok(HostIdsHandle {
            slot,
            ids: ids.as_ptr(),
            targets: targets.as_ptr(),
            len: ids.len(),
        })
    }
}

/// Pinned (page-locked) host staging for async H2D copies.
///
/// No pinned-memory API exists in `src/rocm.rs` today
/// (`copy_from_host` is a synchronous pageable `hipMemcpy`, which
/// also implicitly synchronizes). The rocm-side API this trait is
/// waiting for, exactly:
///
/// ```text
/// // src/rocm.rs (requested, not present):
/// pub struct PinnedBufferU32 { /* hipHostMalloc'd */ }
/// impl PinnedBufferU32 {
///     pub fn new(len: usize) -> Result<Self>;
///     pub fn as_mut_slice(&mut self) -> &mut [u32];
///     pub fn as_slice(&self) -> &[u32];
///     pub fn len(&self) -> usize;
/// }
/// impl DeviceBufferU32 {
///     /// hipMemcpyAsync H2D on `stream` from pinned staging;
///     /// capture-legal only for the D2D leg, so graph replay uses
///     /// copy_from_device from a staging device buffer instead.
///     pub fn copy_from_pinned_async(
///         &self, src: &PinnedBufferU32, stream: &Stream,
///     ) -> Result<()>;
/// }
/// ```
///
/// Until then [`PageableStaging`] is the honest fallback: same
/// interface, pageable memory, no async benefit claimed.
pub trait PinnedStaging {
    /// Stage `ids` into the staging buffer and return the staged
    /// slice (pinned memory in a real implementation).
    fn stage(&mut self, ids: &[u32]) -> Result<&[u32]>;
    /// Whether the staging memory is actually pinned.
    fn is_pinned(&self) -> bool;
}

/// Pageable fallback for [`PinnedStaging`].
#[derive(Default)]
pub struct PageableStaging {
    buf: Vec<u32>,
}

impl PinnedStaging for PageableStaging {
    fn stage(&mut self, ids: &[u32]) -> Result<&[u32]> {
        self.buf.clear();
        self.buf.extend_from_slice(ids);
        Ok(&self.buf)
    }

    fn is_pinned(&self) -> bool {
        false
    }
}

/// ROCm ids uploader over persistent `DeviceBufferU32` slots,
/// using only the existing public `crate::rocm` API. Copies are
/// synchronous pageable `hipMemcpy` (see [`PinnedStaging`] for the
/// async/pinned API still needed); what this already buys is stable
/// device addresses across micro-batches, which is the graph
/// capture prerequisite on the ids side. The compute side still
/// needs `functional::embedding` / `cross_entropy` variants taking
/// `&DeviceBufferU32` instead of `&[usize]` to consume the slots
/// without re-uploading (requested signature in the handoff notes).
#[cfg(feature = "rocm")]
pub struct RocmIdsUploader {
    slots: [Option<(crate::rocm::DeviceBufferU32, crate::rocm::DeviceBufferU32)>; 2],
    staging: PageableStaging,
}

/// Handle from [`RocmIdsUploader`]: slot + stable device pointers.
#[cfg(feature = "rocm")]
#[derive(Clone, Copy, Debug)]
pub struct RocmIdsHandle {
    pub slot: usize,
    pub ids: *const u32,
    pub targets: *const u32,
    pub len: usize,
}

#[cfg(feature = "rocm")]
impl RocmIdsUploader {
    pub fn new() -> Self {
        RocmIdsUploader {
            slots: [None, None],
            staging: PageableStaging::default(),
        }
    }

    /// The persistent device buffers of a slot, for compute-side
    /// consumers that take `&DeviceBufferU32`.
    pub fn slot_buffers(
        &self,
        slot: usize,
    ) -> Option<&(crate::rocm::DeviceBufferU32, crate::rocm::DeviceBufferU32)> {
        self.slots[slot % 2].as_ref()
    }
}

#[cfg(feature = "rocm")]
impl Default for RocmIdsUploader {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "rocm")]
impl IdsUploader for RocmIdsUploader {
    type Handle = RocmIdsHandle;

    fn preupload(&mut self, slot: usize, x: &[usize], y: &[usize]) -> Result<RocmIdsHandle> {
        if x.len() != y.len() {
            return Err(Error::InvalidArgument(format!(
                "preupload: x len {} != y len {}",
                x.len(),
                y.len()
            )));
        }
        let slot = slot % 2;
        let len = x.len();
        // (Re)allocate only on shape change; same-shape uploads
        // reuse the slot so device addresses stay stable.
        let needs_alloc = match &self.slots[slot] {
            Some((ids, _)) => ids.len() != len,
            None => true,
        };
        if needs_alloc {
            self.slots[slot] = Some((
                crate::rocm::DeviceBufferU32::new(len)?,
                crate::rocm::DeviceBufferU32::new(len)?,
            ));
        }
        let ids_u32 = usize_slice_to_u32(x)?;
        let targets_u32 = usize_slice_to_u32(y)?;
        // Stage through the staging interface so swapping in pinned
        // memory later touches one place. (Pageable today: the
        // staged slice is what copy_from_host reads.)
        let staged_ids = self.staging.stage(&ids_u32)?.to_vec();
        let staged_targets = self.staging.stage(&targets_u32)?.to_vec();
        let (ids_buf, targets_buf) = self.slots[slot].as_ref().expect("slot allocated");
        ids_buf.copy_from_host(&staged_ids)?;
        targets_buf.copy_from_host(&staged_targets)?;
        Ok(RocmIdsHandle {
            slot,
            ids: ids_buf.as_ptr(),
            targets: targets_buf.as_ptr(),
            len,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_reproducible_and_state_roundtrip() {
        let mut a = SplitMix64::new(42);
        let seq_a: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let mut b = SplitMix64::new(42);
        let seq_b: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        assert_eq!(seq_a, seq_b);
        // Different seed, different stream (overwhelmingly likely;
        // deterministic here).
        let mut c = SplitMix64::new(43);
        assert_ne!(seq_a[0], c.next_u64());
        // State export/restore continues the exact sequence.
        let mut d = SplitMix64::new(7);
        for _ in 0..5 {
            d.next_u64();
        }
        let state = d.state();
        let next1: Vec<u64> = (0..4).map(|_| d.next_u64()).collect();
        let mut e = SplitMix64::new(0);
        e.set_state(state);
        let next2: Vec<u64> = (0..4).map(|_| e.next_u64()).collect();
        assert_eq!(next1, next2);
        // next_below stays in range and covers small ranges.
        let mut f = SplitMix64::new(1);
        let mut seen = [false; 10];
        for _ in 0..1000 {
            let v = f.next_below(10);
            assert!(v < 10);
            seen[v as usize] = true;
        }
        assert!(seen.iter().all(|&s| s), "next_below(10) coverage {seen:?}");
    }

    #[test]
    fn batch_shift_and_seed_reproducibility() {
        // Token i has value i, so the shift is directly checkable:
        // y[row][j] == x[row][j] + 1 everywhere.
        let data = MemoryTokens::new((0..1000).collect());
        let mut s1 = BatchSampler::new(&data, 16, 123).unwrap();
        let (x, y) = s1.next_batch(4, 16);
        assert_eq!(x.len(), 64);
        for j in 0..64 {
            assert_eq!(y[j], x[j] + 1, "shift at {j}");
        }
        // Rows are contiguous windows.
        for row in 0..4 {
            for j in 1..16 {
                assert_eq!(x[row * 16 + j], x[row * 16 + j - 1] + 1);
            }
        }
        // Same seed -> identical batches; sampler state restore ->
        // identical continuation.
        let mut s2 = BatchSampler::new(&data, 16, 123).unwrap();
        assert_eq!(s2.next_batch(4, 16), (x.clone(), y.clone()));
        let state = s1.rng_state();
        let cont1 = s1.next_batch(2, 16);
        let mut s3 = BatchSampler::new(&data, 16, 999).unwrap();
        s3.set_rng_state(state);
        assert_eq!(s3.next_batch(2, 16), cont1);
        // bakeoff bound: start < len-seq-1, so x max <= len-3 here
        // (start <= len-seq-2, last x index start+seq-1 <= len-3).
        let mut s4 = BatchSampler::new(&data, 16, 5).unwrap();
        for _ in 0..200 {
            let (x, y) = s4.next_batch(8, 16);
            assert!(x.iter().all(|&t| t <= 1000 - 3));
            assert!(y.iter().all(|&t| t <= 1000 - 2));
        }
    }

    #[test]
    fn bin_roundtrip_u16_u32_and_errors() {
        let dir = std::env::temp_dir().join(format!("morel-flow-data-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // u16 roundtrip through a real file.
        let toks: Vec<u32> = vec![0, 1, 32767, 65535, 42, 1000];
        let mut bytes = Vec::new();
        for &t in &toks {
            bytes.extend_from_slice(&(t as u16).to_le_bytes());
        }
        let p16 = dir.join("t16.bin");
        std::fs::write(&p16, &bytes).unwrap();
        let d16 = BinTokens::open(&p16, TokenDtype::U16).unwrap();
        assert_eq!(d16.tokens(), toks.as_slice());
        assert_eq!(d16.max_token(), Some(65535));
        assert_eq!(d16.dtype(), TokenDtype::U16);

        // u32 roundtrip, values beyond u16 range.
        let toks32: Vec<u32> = vec![0, 70000, u32::MAX - 1, 5];
        let mut bytes = Vec::new();
        for &t in &toks32 {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        let p32 = dir.join("t32.bin");
        std::fs::write(&p32, &bytes).unwrap();
        let d32 = BinTokens::open(&p32, TokenDtype::U32).unwrap();
        assert_eq!(d32.tokens(), toks32.as_slice());
        assert_eq!(d32.max_token(), Some(u32::MAX - 1));

        // Odd size for u16, empty file, missing file: Err, no panic.
        assert!(BinTokens::from_bytes(&[1, 2, 3], TokenDtype::U16).is_err());
        assert!(BinTokens::from_bytes(&[], TokenDtype::U32).is_err());
        assert!(BinTokens::open(&dir.join("nope.bin"), TokenDtype::U16).is_err());
        // Reading u32 data as u16 "works" byte-wise (size divisible)
        // but yields different tokens — dtype is the caller's call,
        // documented; max_token/vocab checks catch gross mistakes.
        let misread = BinTokens::open(&p32, TokenDtype::U16).unwrap();
        assert_eq!(misread.len(), 8);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn sampler_rejects_short_dataset() {
        let data = MemoryTokens::new(vec![1, 2, 3]);
        // seq=2 needs >= 4 tokens under bakeoff's bound.
        assert!(BatchSampler::new(&data, 2, 0).is_err());
        let data = MemoryTokens::new(vec![1, 2, 3, 4]);
        assert!(BatchSampler::new(&data, 2, 0).is_ok());
        let mut s = BatchSampler::new(&data, 2, 0).unwrap();
        assert!(s.try_next_batch(0, 2).is_err());
        assert!(s.try_next_batch(1, 0).is_err());
        assert!(s.try_next_batch(1, 8).is_err());
    }

    #[test]
    fn synthetic_pattern_is_learnable_rule() {
        let data = SyntheticTokens::new(10000, 64, 3);
        assert_eq!(data.len(), 10000);
        assert_eq!(data.max_token(), Some(63));
        // Deterministic next-token rule: token[i+1] = token[i] + step.
        for i in 0..100 {
            let a = data.token(i);
            let b = data.token(i + 1);
            assert_eq!(b, (a + 7) % 64, "i={i}");
        }
        // Same seed same stream; different seed shifted.
        let same = SyntheticTokens::new(100, 64, 3);
        assert_eq!(data.token(50), same.token(50));
    }
    #[test]
    fn prefetch_matches_synchronous_sequence() {
        let data = MemoryTokens::new((0..100_000u32).map(|i| i % 32768).collect());
        // Synchronous reference from a mid-stream RNG state.
        let mut sync_sampler = BatchSampler::new(&data, 64, 42).unwrap();
        for _ in 0..3 {
            sync_sampler.next_batch(4, 64);
        }
        let start_state = sync_sampler.rng_state();
        let expected: Vec<(Vec<usize>, Vec<usize>)> =
            (0..50).map(|_| sync_sampler.next_batch(4, 64)).collect();

        std::thread::scope(|scope| {
            let mut pf =
                PrefetchSampler::spawn(scope, &data, 64, start_state, 4, 2).unwrap();
            assert_eq!(pf.depth(), 2);
            for (i, (ex, ey)) in expected.iter().enumerate() {
                let batch = pf.next_batch().unwrap();
                assert_eq!(&batch.x, ex, "batch {i} x");
                assert_eq!(&batch.y, ey, "batch {i} y");
            }
            // Fully consumed up to the queue: stop returns the state
            // of the first unconsumed batch, and resuming from it
            // continues the synchronous sequence.
            let resume = pf.stop().unwrap();
            let mut resumed = BatchSampler::new(&data, 64, 0).unwrap();
            resumed.set_rng_state(resume);
            assert_eq!(resumed.next_batch(4, 64), sync_sampler.next_batch(4, 64));
        });
    }

    #[test]
    fn prefetch_checkpoint_state_and_early_stop_resume_exactly() {
        let data = MemoryTokens::new((0..100_000u32).map(|i| (i * 7) % 32768).collect());
        let mut sync_sampler = BatchSampler::new(&data, 32, 7).unwrap();
        let expected: Vec<(Vec<usize>, Vec<usize>)> =
            (0..20).map(|_| sync_sampler.next_batch(2, 32)).collect();

        std::thread::scope(|scope| {
            let mut pf = PrefetchSampler::spawn(
                scope,
                &data,
                32,
                BatchSampler::new(&data, 32, 7).unwrap().rng_state(),
                2,
                2,
            )
            .unwrap();
            // Consume 5, then checkpoint: the saved state must
            // replay batch 5 (0-based) first.
            for i in 0..5 {
                let b = pf.next_batch().unwrap();
                assert_eq!((b.x, b.y), expected[i]);
            }
            let ckpt = pf.checkpoint_state().unwrap();
            // Checkpointing must not disturb the stream.
            let b = pf.next_batch().unwrap();
            assert_eq!((b.x, b.y), expected[5]);
            let mut resumed = BatchSampler::new(&data, 32, 0).unwrap();
            resumed.set_rng_state(ckpt);
            assert_eq!(resumed.next_batch(2, 32), expected[5]);
            // Early stop with a full queue: resume continues at the
            // first unconsumed batch (index 6).
            let resume = pf.stop().unwrap();
            let mut resumed = BatchSampler::new(&data, 32, 0).unwrap();
            resumed.set_rng_state(resume);
            assert_eq!(resumed.next_batch(2, 32), expected[6]);
        });
    }

    #[test]
    fn prefetch_drop_without_stop_and_invalid_args() {
        let data = MemoryTokens::new((0..10_000u32).collect());
        // Drop with a full queue must shut the worker down, not hang
        // (this test completing is the assertion; scope join would
        // deadlock otherwise).
        std::thread::scope(|scope| {
            let mut pf = PrefetchSampler::spawn(scope, &data, 16, 1, 2, 2).unwrap();
            let _ = pf.next_batch().unwrap();
            drop(pf);
        });
        // Immediate drop before any consumption.
        std::thread::scope(|scope| {
            let pf = PrefetchSampler::spawn(scope, &data, 16, 1, 2, 1).unwrap();
            drop(pf);
        });
        // Invalid arguments error at spawn, never panic/hang.
        std::thread::scope(|scope| {
            assert!(PrefetchSampler::spawn(scope, &data, 16, 1, 2, 0).is_err());
            assert!(PrefetchSampler::spawn(scope, &data, 16, 1, 0, 2).is_err());
            assert!(PrefetchSampler::spawn(scope, &data, 100_000, 1, 2, 2).is_err());
        });
    }

    #[test]
    fn double_buffer_uploader_alternates_and_reuses_slots() {
        let mut up = DoubleBufferUploader::new(HostIdsUploader::new());
        let h0 = up.preupload_next(&[1, 2, 3], &[2, 3, 4]).unwrap();
        assert_eq!(h0.slot, 0);
        assert_eq!(h0.len, 3);
        let h1 = up.preupload_next(&[5, 6, 7], &[6, 7, 8]).unwrap();
        assert_eq!(h1.slot, 1);
        // Slot 0 contents untouched by the slot-1 upload.
        assert_eq!(up.inner().slot(0), (&[1u32, 2, 3][..], &[2u32, 3, 4][..]));
        assert_eq!(up.inner().slot(1), (&[5u32, 6, 7][..], &[6u32, 7, 8][..]));
        // Third upload reuses slot 0 storage (same address once
        // capacity is warm — the graph-capture stability contract).
        let h2 = up.preupload_next(&[9, 10, 11], &[10, 11, 12]).unwrap();
        assert_eq!(h2.slot, 0);
        assert_eq!(h2.ids, h0.ids);
        assert_eq!(up.uploads(), 3);
        assert_eq!(up.next_slot(), 1);
        // Length mismatch and u32 overflow are errors, not truncations.
        assert!(up.preupload_next(&[1], &[1, 2]).is_err());
        #[cfg(target_pointer_width = "64")]
        assert!(up
            .preupload_next(&[(u32::MAX as usize) + 1], &[0])
            .is_err());
        // Pageable staging reports itself honestly.
        let mut staging = PageableStaging::default();
        assert!(!staging.is_pinned());
        assert_eq!(staging.stage(&[4, 5]).unwrap(), &[4, 5]);
    }

    #[test]
    fn copy_range_u32_matches_usize_path() {
        let data = MemoryTokens::new((0..1000u32).map(|i| i * 3 % 32768).collect());
        let mut a = vec![0usize; 128];
        let mut b = vec![0u32; 128];
        data.copy_range(100, &mut a);
        data.copy_range_u32(100, &mut b);
        assert!(a.iter().zip(&b).all(|(&x, &y)| x == y as usize));
        // SyntheticTokens uses the trait default.
        let synth = SyntheticTokens::new(1000, 64, 3);
        synth.copy_range_u32(10, &mut b[..16]);
        assert!(b[..16]
            .iter()
            .enumerate()
            .all(|(i, &t)| t == synth.token(10 + i)));
        // PrefetchedBatch u32 conversion.
        let batch = PrefetchedBatch {
            x: vec![1, 2],
            y: vec![2, 3],
            rng_state_before: 0,
        };
        assert_eq!(batch.ids_u32().unwrap(), (vec![1, 2], vec![2, 3]));
    }

    fn write_token_file(
        dir: &std::path::Path,
        name: &str,
        toks: &[u32],
        dtype: TokenDtype,
    ) -> std::path::PathBuf {
        let mut bytes = Vec::new();
        for &t in toks {
            match dtype {
                TokenDtype::U16 => bytes.extend_from_slice(&(t as u16).to_le_bytes()),
                TokenDtype::U32 => bytes.extend_from_slice(&t.to_le_bytes()),
            }
        }
        let path = dir.join(name);
        std::fs::write(&path, &bytes).unwrap();
        path
    }

    fn mmap_test_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "morel-flow-mmap-test-{}-{tag}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn mmap_matches_bin_tokens_same_seed_batches() {
        let dir = mmap_test_dir("match");
        for dtype in [TokenDtype::U16, TokenDtype::U32] {
            // Deterministic pseudo-random-ish stream incl. edge ids.
            let n = 200_000usize;
            let toks: Vec<u32> = (0..n as u32)
                .map(|i| {
                    let v = i.wrapping_mul(2_654_435_761) >> 16;
                    match dtype {
                        TokenDtype::U16 => v % 32768,
                        TokenDtype::U32 => v % 100_003,
                    }
                })
                .collect();
            let path = write_token_file(&dir, "corpus.bin", &toks, dtype);
            let bin = BinTokens::open(&path, dtype).unwrap();
            let mmap = MmapTokens::open(&path, dtype).unwrap();
            assert_eq!(mmap.len(), bin.len());
            assert_eq!(mmap.dtype(), dtype);
            assert_eq!(mmap.byte_len(), n * dtype.bytes_per_token());
            assert_eq!(mmap.is_mmap_backed(), MmapTokens::IS_MMAP_BACKED);
            assert_eq!(mmap.is_mmap_backed(), cfg!(unix));
            // max_token is None (no scan at open); explicit scan agrees.
            assert_eq!(mmap.max_token(), None);
            assert_eq!(Some(mmap.scan_max_token()), bin.max_token());
            // Point reads and both copy paths agree everywhere sampled.
            for i in (0..n).step_by(997) {
                assert_eq!(mmap.token(i), bin.token(i), "token {i}");
                assert_eq!(mmap.try_token(i), Some(bin.token(i)));
            }
            let mut a = vec![0usize; 4096];
            let mut b = vec![0usize; 4096];
            let mut a32 = vec![0u32; 4096];
            let mut b32 = vec![0u32; 4096];
            bin.copy_range(12345, &mut a);
            mmap.copy_range(12345, &mut b);
            bin.copy_range_u32(12345, &mut a32);
            mmap.copy_range_u32(12345, &mut b32);
            assert_eq!(a, b);
            assert_eq!(a32, b32);
            // Same seed => batch-for-batch identical x/y vs the
            // whole-file backend (the resume/switch contract).
            let mut s_bin = BatchSampler::new(&bin, 2048, 1337).unwrap();
            let mut s_mmap = BatchSampler::new(&mmap, 2048, 1337).unwrap();
            for batch in 0..100 {
                assert_eq!(
                    s_mmap.next_batch(8, 2048),
                    s_bin.next_batch(8, 2048),
                    "batch {batch} dtype {dtype:?}"
                );
            }
            assert_eq!(s_mmap.rng_state(), s_bin.rng_state());
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn mmap_errors_and_checked_windows() {
        let dir = mmap_test_dir("errors");
        // Empty file, truncated/misaligned sizes, missing file,
        // directory: all Err, never panic.
        let empty = dir.join("empty.bin");
        std::fs::write(&empty, []).unwrap();
        assert!(MmapTokens::open(&empty, TokenDtype::U16).is_err());
        let odd = dir.join("odd.bin");
        std::fs::write(&odd, [1u8, 2, 3]).unwrap();
        assert!(MmapTokens::open(&odd, TokenDtype::U16).is_err());
        let six = dir.join("six.bin");
        std::fs::write(&six, [0u8; 6]).unwrap();
        assert!(MmapTokens::open(&six, TokenDtype::U32).is_err());
        assert!(MmapTokens::open(&six, TokenDtype::U16).is_ok());
        assert!(MmapTokens::open(&dir.join("nope.bin"), TokenDtype::U16).is_err());
        assert!(MmapTokens::open(&dir, TokenDtype::U16).is_err());

        // Checked windows: OOB is Err/None, not a panic or a read
        // past the mapping; in-bounds edge window works.
        let toks: Vec<u32> = (0..100).collect();
        let path = write_token_file(&dir, "small.bin", &toks, TokenDtype::U16);
        let mmap = MmapTokens::open(&path, TokenDtype::U16).unwrap();
        assert_eq!(mmap.try_token(99), Some(99));
        assert_eq!(mmap.try_token(100), None);
        let mut out = vec![0usize; 4];
        assert!(mmap.try_copy_range(96, &mut out).is_ok());
        assert_eq!(out, vec![96, 97, 98, 99]);
        assert!(mmap.try_copy_range(97, &mut out).is_err());
        assert!(mmap.try_copy_range(usize::MAX, &mut out).is_err());
        let mut out32 = vec![0u32; 4];
        assert!(mmap.try_copy_range_u32(100, &mut out32).is_err());
        // Window longer than the corpus: sampler rejects up front.
        assert!(BatchSampler::new(&mmap, 99, 0).is_err());
        let mut s = BatchSampler::new(&mmap, 16, 0).unwrap();
        assert!(s.try_next_batch(1, 99).is_err());
        assert!(s.try_next_batch(1, 16).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn mmap_prefetch_and_rng_checkpoint_resume() {
        let dir = mmap_test_dir("prefetch");
        let toks: Vec<u32> = (0..100_000u32).map(|i| (i * 7) % 32768).collect();
        let path = write_token_file(&dir, "corpus.bin", &toks, TokenDtype::U16);
        let mmap = MmapTokens::open(&path, TokenDtype::U16).unwrap();

        // Synchronous reference + checkpoint state mid-stream.
        let mut sync_sampler = BatchSampler::new(&mmap, 64, 42).unwrap();
        for _ in 0..3 {
            sync_sampler.next_batch(4, 64);
        }
        let ckpt_state = sync_sampler.rng_state();
        let expected: Vec<(Vec<usize>, Vec<usize>)> =
            (0..30).map(|_| sync_sampler.next_batch(4, 64)).collect();

        // Prefetch over the mmap (worker thread reads the mapping
        // through &MmapTokens: the Sync contract in action).
        std::thread::scope(|scope| {
            let mut pf = PrefetchSampler::spawn(scope, &mmap, 64, ckpt_state, 4, 2).unwrap();
            for (i, (ex, ey)) in expected.iter().enumerate() {
                let batch = pf.next_batch().unwrap();
                assert_eq!(&batch.x, ex, "prefetch batch {i} x");
                assert_eq!(&batch.y, ey, "prefetch batch {i} y");
            }
            let resume = pf.stop().unwrap();
            let mut resumed = BatchSampler::new(&mmap, 64, 0).unwrap();
            resumed.set_rng_state(resume);
            assert_eq!(resumed.next_batch(4, 64), sync_sampler.next_batch(4, 64));
        });

        // Checkpoint restore into a *fresh mapping* of the same
        // file (process restart shape): identical continuation.
        drop(mmap);
        let remapped = MmapTokens::open(&path, TokenDtype::U16).unwrap();
        let mut restored = BatchSampler::new(&remapped, 64, 999).unwrap();
        restored.set_rng_state(ckpt_state);
        for (i, exp) in expected.iter().enumerate() {
            assert_eq!(&restored.next_batch(4, 64), exp, "restored batch {i}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn mmap_send_sync_and_reopen_drop_cycles() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MmapTokens>();
        let dir = mmap_test_dir("reopen");
        let toks: Vec<u32> = (0..10_000u32).map(|i| i % 32768).collect();
        let path = write_token_file(&dir, "corpus.bin", &toks, TokenDtype::U16);
        // Repeated map/drop (munmap RAII): no fd/mapping exhaustion,
        // contents stable across cycles.
        for _ in 0..200 {
            let mmap = MmapTokens::open(&path, TokenDtype::U16).unwrap();
            assert_eq!(mmap.token(9999), 9999 % 32768);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// RSS of the mmap backend vs whole-file `BinTokens` on a
    /// 256M-token u16 corpus (512 MiB file; `BinTokens` expands to
    /// 1 GiB of `u32`). Ignored by default (writes a 512 MiB temp
    /// file, samples 30k batches); run each mode in its own
    /// process so RSS is uncontaminated:
    ///
    /// ```text
    /// MOREL_MMAP_BENCH_DIR=/path/with/space MOREL_RSS_MODE=mmap \
    ///   cargo test --release bench_mmap_rss -- --ignored --nocapture
    /// MOREL_MMAP_BENCH_DIR=/path/with/space MOREL_RSS_MODE=bin \
    ///   cargo test --release bench_mmap_rss -- --ignored --nocapture
    /// ```
    ///
    /// The corpus file is kept between runs (delete it manually).
    /// Page cache is warm by default (the file was just written /
    /// previously read); set `MOREL_RSS_EVICT=1` to evict it via
    /// `posix_fadvise(DONTNEED)` first for cold-cache fault-in
    /// (random reads then bound on disk, not RSS). Reports VmRSS
    /// plus the smaps_rollup split. Note the accounting subtlety:
    /// faulted-in `MAP_PRIVATE` file pages count as
    /// *Private_Clean* (not Shared_Clean), but they are clean
    /// page-cache pages the kernel can drop and re-fault — the
    /// number that must stay flat is Private_Dirty (true
    /// anonymous RAM); Private_Clean growing toward file size
    /// under no memory pressure is expected and reclaimable.
    #[test]
    #[ignore]
    fn bench_mmap_rss() {
        use std::io::Write;
        let dir = std::env::var_os("MOREL_MMAP_BENCH_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let tokens: u64 = 256_000_000;
        let path = dir.join("morel-mmap-bench-256m-u16.bin");
        let want_bytes = tokens * 2;
        let have_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if have_bytes != want_bytes {
            eprintln!("generating {} ({want_bytes} bytes)", path.display());
            let file = std::fs::File::create(&path).unwrap();
            let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
            let mut chunk = vec![0u8; 2_000_000];
            let mut i: u64 = 0;
            while i < tokens {
                let n = ((tokens - i) as usize).min(chunk.len() / 2);
                for j in 0..n {
                    let v = (((i + j as u64).wrapping_mul(2_654_435_761)) >> 16) % 32768;
                    chunk[j * 2..j * 2 + 2].copy_from_slice(&(v as u16).to_le_bytes());
                }
                w.write_all(&chunk[..n * 2]).unwrap();
                i += n as u64;
            }
            w.flush().unwrap();
        }
        // Evict the corpus from page cache so mmap fault-in below
        // is genuinely demand-driven (best-effort, Linux).
        #[cfg(target_os = "linux")]
        if std::env::var_os("MOREL_RSS_EVICT").is_some() {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            if let Ok(f) = std::fs::File::open(&path) {
                // POSIX_FADV_DONTNEED = 4 on Linux.
                unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, 4) };
            }
        }

        fn rss_kb() -> (u64, u64, u64, u64) {
            // (VmRSS, Private_Dirty, Private_Clean, Shared_Clean) KiB.
            let mut vmrss = 0u64;
            if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
                for line in s.lines() {
                    if let Some(v) = line.strip_prefix("VmRSS:") {
                        vmrss = v.trim().trim_end_matches("kB").trim().parse().unwrap_or(0);
                    }
                }
            }
            let (mut priv_dirty, mut priv_clean, mut shared_clean) = (0u64, 0u64, 0u64);
            if let Ok(s) = std::fs::read_to_string("/proc/self/smaps_rollup") {
                for line in s.lines() {
                    let mut parts = line.split_whitespace();
                    let (key, val) = (parts.next().unwrap_or(""), parts.next().unwrap_or("0"));
                    let kb: u64 = val.parse().unwrap_or(0);
                    match key {
                        "Private_Dirty:" => priv_dirty = kb,
                        "Private_Clean:" => priv_clean = kb,
                        "Shared_Clean:" => shared_clean = kb,
                        _ => {}
                    }
                }
            }
            (vmrss, priv_dirty, priv_clean, shared_clean)
        }
        fn report(tag: &str) {
            let (vmrss, priv_dirty, priv_clean, shared) = rss_kb();
            println!(
                "{tag}: VmRSS {:.1} MiB | private-dirty {:.1} MiB | \
                 private-clean {:.1} MiB | shared-clean {:.1} MiB",
                vmrss as f64 / 1024.0,
                priv_dirty as f64 / 1024.0,
                priv_clean as f64 / 1024.0,
                shared as f64 / 1024.0
            );
        }

        let mode = std::env::var("MOREL_RSS_MODE").unwrap_or_else(|_| "mmap".into());
        println!("mode={mode} corpus={tokens} tokens u16 file={} MiB", want_bytes / (1 << 20));
        report("baseline (before open)");
        let (micro, seq) = (8usize, 2048usize);
        let total_batches = 30_000usize;
        let mut sink = 0usize;
        // One sampling loop over whichever backend; a closure per
        // backend keeps the sampler types concrete.
        macro_rules! run {
            ($data:expr) => {{
                let data = $data;
                report("after open");
                let mut sampler = BatchSampler::new(&data, seq, 1337).unwrap();
                for batch in 1..=total_batches {
                    let (x, y) = sampler.next_batch(micro, seq);
                    sink = sink.wrapping_add(x[0] + y[seq - 1]);
                    if batch == 1_000 || batch == 10_000 || batch == total_batches {
                        report(&format!("after {batch} batches"));
                    }
                }
                println!("sink {sink}");
            }};
        }
        match mode.as_str() {
            "mmap" => run!(MmapTokens::open(&path, TokenDtype::U16).unwrap()),
            "bin" => run!(BinTokens::open(&path, TokenDtype::U16).unwrap()),
            other => panic!("MOREL_RSS_MODE must be mmap|bin, got {other}"),
        }
    }

    /// Host sampling cost at the training shape (mb8 x seq2048).
    /// Ignored by default (allocates a 64M-token corpus); run with
    /// `cargo test --release bench_sampling_cost -- --ignored
    /// --nocapture` and record the numbers in BENCHMARK.md.
    #[test]
    #[ignore]
    fn bench_sampling_cost() {
        use std::time::Instant;
        let (micro, seq) = (8usize, 2048usize);
        for corpus_tokens in [8_000_000usize, 64_000_000] {
            let data = MemoryTokens::new(
                (0..corpus_tokens as u32).map(|i| i % 32768).collect(),
            );
            let mut sampler = BatchSampler::new(&data, seq, 1337).unwrap();
            for _ in 0..20 {
                sampler.next_batch(micro, seq);
            }
            let reps = 300;
            let mut times = Vec::with_capacity(reps);
            let mut sink = 0usize;
            for _ in 0..reps {
                let t = Instant::now();
                let (x, y) = sampler.next_batch(micro, seq);
                times.push(t.elapsed().as_secs_f64() * 1e3);
                sink += x[0] + y[0];
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = times[reps / 2];
            let mean = times.iter().sum::<f64>() / reps as f64;
            // u32 conversion of one batch (ids+targets).
            let (x, y) = sampler.next_batch(micro, seq);
            let t = Instant::now();
            for _ in 0..reps {
                let a = usize_slice_to_u32(&x).unwrap();
                let b = usize_slice_to_u32(&y).unwrap();
                sink += a[0] as usize + b[0] as usize;
            }
            let conv_ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
            // Prefetch consumer throughput (worker sampling only,
            // consumer just receives): batches/sec the data path can
            // sustain, vs 16,384 tok/micro-batch demand.
            let pf_batches = 300;
            let pf_ms = std::thread::scope(|scope| {
                let mut pf = PrefetchSampler::spawn(
                    scope,
                    &data,
                    seq,
                    sampler.rng_state(),
                    micro,
                    2,
                )
                .unwrap();
                let t = Instant::now();
                for _ in 0..pf_batches {
                    let b = pf.next_batch().unwrap();
                    sink += b.x[0];
                }
                let ms = t.elapsed().as_secs_f64() * 1e3 / pf_batches as f64;
                pf.stop().unwrap();
                ms
            });
            println!(
                "corpus {corpus_tokens} tok: sample mb{micro}xseq{seq} \
                 median {median:.3} ms mean {mean:.3} ms; u32 convert \
                 {conv_ms:.3} ms; prefetch {pf_ms:.3} ms/batch \
                 (sink {sink})"
            );
            println!(
                "  step share: accum16 sampling {:.2} ms vs step \
                 14564 ms @18k tok/s ({:.3}%), 8738 ms @30k ({:.3}%)",
                median * 16.0,
                median * 16.0 / 14564.0 * 100.0,
                median * 16.0 / 8738.0 * 100.0,
            );
        }
    }

    #[test]
    fn epoch_sampler_covers_each_chunk_once_per_epoch() {
        // Token i = i; seq 9 => chunk 10 tokens, 100 chunks in 1000.
        let data = MemoryTokens::new((0..1000).collect());
        let mut s = EpochSampler::new(&data, 9, 42).unwrap();
        assert_eq!(s.num_chunks(), 100);
        assert_eq!(s.rows_per_epoch(), 100);
        let mut starts = Vec::new();
        for _ in 0..10 {
            let (x, y) = s.next_batch(10, 9);
            for row in 0..10 {
                starts.push(x[row * 9]);
                // Shift + contiguity within the chunk.
                for j in 0..9 {
                    assert_eq!(y[row * 9 + j], x[row * 9 + j] + 1);
                    assert_eq!(x[row * 9 + j], x[row * 9] + j);
                }
            }
        }
        starts.sort_unstable();
        let want: Vec<usize> = (0..100).map(|k| k * 10).collect();
        assert_eq!(starts, want, "epoch 0 must cover every chunk exactly once");
        // Next batch rolls into epoch 1 with a different order
        // (deterministic for this seed) but same coverage.
        assert_eq!(s.epoch(), 0);
        let (x1, _) = s.next_batch(10, 9);
        assert_eq!(s.epoch(), 1);
        let mut s_fresh = EpochSampler::new(&data, 9, 42).unwrap();
        let (x0, _) = s_fresh.next_batch(10, 9);
        assert_ne!(x1, x0, "epoch 1 reshuffles");
    }

    #[test]
    fn epoch_sampler_state_restore_and_shards() {
        let data = MemoryTokens::new((0..5000).collect());
        let mut s = EpochSampler::new(&data, 15, 7).unwrap();
        for _ in 0..3 {
            s.next_batch(8, 15);
        }
        let state = s.state();
        let cont = s.next_batch(8, 15);
        let mut restored = EpochSampler::new(&data, 15, 7).unwrap();
        restored.set_state(state);
        assert_eq!(restored.next_batch(8, 15), cont);
        assert_eq!(restored.state(), s.state());

        // Shards: 4 ranks, disjoint chunk sets, union = all chunks.
        // 5000 tokens, seq 9 => 500 chunks.
        let mut all_starts = Vec::new();
        for rank in 0..4 {
            let mut sh = EpochSampler::with_shard(&data, 9, 99, rank, 4).unwrap();
            assert_eq!(sh.rows_per_epoch(), 125);
            for _ in 0..125 {
                let (x, _) = sh.next_batch(1, 9);
                all_starts.push(x[0]);
            }
        }
        all_starts.sort_unstable();
        let want: Vec<usize> = (0..500).map(|k| k * 10).collect();
        assert_eq!(all_starts, want);
        // Invalid shard / seq mismatch / too-small corpus: Err.
        assert!(EpochSampler::with_shard(&data, 9, 1, 4, 4).is_err());
        assert!(EpochSampler::new(&data, 9, 1).unwrap().try_next_batch(2, 8).is_err());
        let tiny = MemoryTokens::new(vec![1, 2, 3]);
        assert!(EpochSampler::new(&tiny, 9, 1).is_err());
    }

}
