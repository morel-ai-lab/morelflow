#!/usr/bin/env python3
"""Convert bakeoff PyTorch checkpoints (ckpt.pt) <-> MFTE intermediate format.

Pure stdlib (zipfile + a restricted Unpickler). torch does NOT need to be
installed, and no pickle code from the checkpoint is ever executed: the
Unpickler whitelists exactly three things -- collections.OrderedDict,
torch._utils._rebuild_tensor_v2 (replaced by a descriptor recorder), and
torch *Storage type names (recorded as strings). persistent_load only
records storage descriptors (key/dtype/location/numel); tensor bytes are
streamed straight out of the zip archive. Anything else in the pickle is
a hard error.

Subcommands:
  inspect    ckpt.pt | file.mfte | file.mfck   print structure summary
  export     ckpt.pt -> file.mfte              (PyTorch -> intermediate)
  import     file.mfte -> ckpt.pt              (intermediate -> PyTorch,
                                                for rollback; hand-written
                                                torch zip, see below)
  from-mfck  file.mfck -> file.mfte            (MoreLFlow checkpoint ->
                                                intermediate, rollback chain)
  make-tiny  file.mfte                         synthetic tiny MFTE with
                                                known weights/moments, for
                                                end-to-end chain testing

MFTE format v1 (all integers little-endian; the Rust side is
src/torch_import.rs -- keep the two in sync):

  magic "MFTE" | version u32 (=1)
  step u64 | tokens_seen u64 | opt_step u64 (u64::MAX if no optimizer)
  flags u32   bit0: has optimizer moments/hyperparams
              bit1: has gen_state bytes
  arch: name_len u32 + utf8 bytes        (e.g. "delta2-hybrid2-decayaf")
  model config: vocab/d/layers/heads/ffn/seq_len/chunk/max_pos/
                transformer_every  u64 x9, alpha_floor f32, beta_scale f32
  optimizer hyper: lr f64, beta1 f64, beta2 f64, eps f64,
                   wd_decay f64, wd_nodecay f64, fused u8,
                   decoupled_weight_decay u8
                   (lr is the lr stored in the source param_groups, i.e.
                   the lr at save time -- NOT the schedule peak. The peak
                   / warmup / horizon are not in ckpt.pt and must be
                   supplied by the operator on the Rust side.)
  gen_state len u64 | param_count u32 | gen_state raw bytes
                                         (torch RNG state, preserved for
                                          rollback; MoreLFlow cannot
                                          resume its sampler from it)
  entries (source model order, "_orig_mod." prefix stripped):
    name_len u32 + name utf8 | ndim u32 | dims u64[ndim] |
    flags u8 (bit0: moments present) |
    weight f32[numel] | exp_avg f32[numel] | exp_avg_sq f32[numel]
    (moments only when flags bit0 set; absent moments are the decayaf
    `wa.weight` parameters, which get no gradient and hence no AdamW
    state in PyTorch -- absence is recorded, never silently zero-filled
    at this layer; the Rust importer zero-fills and reports them)
  trailer: crc32 u32 over every preceding byte

Everything streams in bounded chunks: a 3.3 GB checkpoint is never loaded
into memory. Validation is strict and loud: missing/extra parameters,
shape mismatches against the config-derived expected set, non-f32
weights/moments, non-contiguous tensors, duplicate names/storages,
optimizer group/state inconsistencies and CRC mismatches all exit
non-zero with a named error. Nothing is silently skipped.

The `import` direction hand-writes a torch zip archive (data.pkl via a
minimal protocol-2 pickle emitter + raw storage entries, ZIP_STORED).
Model entries are emitted in PyTorch definition order (delta blocks:
taps first -- matching model.py / the real ckpt.pt) and optimizer state
is rebuilt decay-first (ndim>=2 group first, then ndim<2, each in model
order), because PyTorch's optimizer.load_state_dict maps state by
position within param_groups, not by name. Parameters with absent
moments get no state entry, exactly as in the original. NOTE: the
resulting ckpt.pt has not been verified with a real torch.load on this
machine (no torch installed); structure/numerics are verified by
re-parsing with this script. Verify on a torch machine before relying
on it for an actual rollback (docs/TRAINING.md).
"""

import argparse
import binascii
import collections
import io
import math
import os
import pickle
import struct
import sys
import zipfile

MFTE_MAGIC = b"MFTE"
MFTE_VERSION = 1
MFCK_MAGIC = b"MFCK"
CHUNK = 8 * 1024 * 1024
U64_MAX = (1 << 64) - 1

KNOWN_ARCH = {
    # arch -> (transformer_every, alpha_floor, beta_scale)
    "delta2-hybrid2-decayaf": (2, 0.9, 0.95),
}


class ConvertError(Exception):
    pass


def fail(msg):
    raise ConvertError(msg)


# ----------------------------------------------------------------------
# Expected parameter set (mirrors src/models.rs; torch definition order)
# ----------------------------------------------------------------------

def expected_params_torch_order(cfg, transformer_every):
    """[(name, shape)] in PyTorch model.py definition order.

    Delta block order (taps first) is taken from the real ckpt.pt
    state-dict order; it matters for optimizer state position mapping
    on rollback. The Rust named_parameters order differs only in taps
    position; the Rust importer maps by name, so MFTE entry order is
    not load-bearing there.
    """
    d, ffn, heads = cfg["d"], cfg["ffn"], cfg["heads"]
    out = [("emb.weight", (cfg["vocab"], d))]
    for i in range(cfg["layers"]):
        p = f"blocks.{i}."
        is_tf = transformer_every > 0 and i % transformer_every == transformer_every - 1
        if is_tf:
            out += [
                (p + "norm.w", (d,)),
                (p + "wq.weight", (d, d)),
                (p + "wk.weight", (d, d)),
                (p + "wv.weight", (d, d)),
                (p + "wo.weight", (d, d)),
                (p + "post.w", (d,)),
                (p + "ffn_gate.weight", (ffn, d)),
                (p + "ffn_up.weight", (ffn, d)),
                (p + "ffn_down.weight", (d, ffn)),
            ]
        else:
            out += [
                (p + "taps", (3, d)),
                (p + "norm.w", (d,)),
                (p + "wqkv.weight", (3 * d, d)),
                (p + "wo.weight", (d, d)),
                (p + "wa.weight", (2, d)),
                (p + "ww.weight", (2, d)),
                (p + "walpha.weight", (heads, d)),
                (p + "post.w", (d,)),
                (p + "wg.weight", (1, d)),
                (p + "ffn_gate_up.weight", (2 * ffn, d)),
                (p + "ffn_down.weight", (d, ffn)),
            ]
    out.append(("last.w", (d,)))
    return out


def strip_compile_prefix(name):
    """blocks.3._orig_mod.wq.weight -> blocks.3.wq.weight (also leading)."""
    if name.startswith("_orig_mod."):
        name = name[len("_orig_mod."):]
    return name.replace("._orig_mod.", ".")


def add_compile_prefix(name):
    """Inverse of strip_compile_prefix for block parameters.

    emb.weight / last.w carry no prefix in the real checkpoint (they are
    not inside the compiled blocks); blocks.{i}.X -> blocks.{i}._orig_mod.X.
    """
    parts = name.split(".", 2)
    if len(parts) == 3 and parts[0] == "blocks" and parts[1].isdigit():
        return f"blocks.{parts[1]}._orig_mod.{parts[2]}"
    return name


def contiguous_strides(shape):
    strides = []
    acc = 1
    for dim in reversed(shape):
        strides.append(acc)
        acc *= dim
    return tuple(reversed(strides))


def numel(shape):
    n = 1
    for dim in shape:
        n *= dim
    return n


# ----------------------------------------------------------------------
# Restricted unpickling of torch data.pkl
# ----------------------------------------------------------------------

class TensorRef:
    __slots__ = ("storage_type", "storage_key", "location", "storage_numel",
                 "offset", "shape", "stride")

    def __init__(self, storage, offset, shape, stride, requires_grad, hooks):
        # storage is the persistent_id tuple recorded by persistent_load:
        # ('storage', storage_type_name, key, location, numel)
        if not (isinstance(storage, tuple) and len(storage) == 5
                and storage[0] == "storage"):
            fail(f"unexpected storage descriptor in pickle: {storage!r}")
        _, self.storage_type, self.storage_key, self.location, \
            self.storage_numel = storage
        self.offset = offset
        self.shape = tuple(shape)
        self.stride = tuple(stride)

    def __repr__(self):
        return (f"TensorRef({self.storage_type} key={self.storage_key} "
                f"loc={self.location} shape={self.shape} "
                f"stride={self.stride} offset={self.offset})")


class _RestrictedUnpickler(pickle.Unpickler):
    """Whitelist unpickler: records descriptors, executes nothing.

    Only collections.OrderedDict is returned as a real callable (it is a
    plain container constructor). _rebuild_tensor_v2 is replaced by
    TensorRef, torch *Storage globals become their type-name strings.
    Every other global is a hard error.
    """

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return TensorRef
        if module in ("torch", "torch.storage") and name.endswith("Storage"):
            return name  # type name only; never constructed
        raise pickle.UnpicklingError(
            f"forbidden global in checkpoint pickle: {module}.{name} "
            f"(whitelist: collections.OrderedDict, "
            f"torch._utils._rebuild_tensor_v2, torch *Storage)")

    def persistent_load(self, pid):
        # Only record the descriptor; bytes stay in the zip archive.
        if not (isinstance(pid, tuple) and len(pid) == 5
                and pid[0] == "storage"):
            raise pickle.UnpicklingError(
                f"unexpected persistent_id in checkpoint pickle: {pid!r}")
        return pid


STORAGE_ELEM_SIZE = {
    "FloatStorage": 4,
    "ByteStorage": 1,
    "CharStorage": 1,
    "ShortStorage": 2,
    "IntStorage": 4,
    "LongStorage": 8,
    "HalfStorage": 2,
    "DoubleStorage": 8,
    "BoolStorage": 1,
    "BFloat16Storage": 2,
}


class TorchCkpt:
    """Parsed ckpt.pt: descriptors only, tensor bytes stay in the zip."""

    def __init__(self, path):
        self.path = path
        try:
            self.zip = zipfile.ZipFile(path)
        except (zipfile.BadZipFile, OSError) as e:
            fail(f"{path}: not a readable zip/torch checkpoint: {e}")
        names = self.zip.namelist()
        pkl_names = [n for n in names if n.endswith("data.pkl")]
        if len(pkl_names) != 1:
            fail(f"{path}: expected exactly one data.pkl entry, "
                 f"found {pkl_names}")
        self.pkl_name = pkl_names[0]
        self.prefix = self.pkl_name[: -len("data.pkl")]
        self.entry_sizes = {i.filename: i.file_size
                            for i in self.zip.infolist()}
        raw = self.zip.read(self.pkl_name)
        try:
            obj = _RestrictedUnpickler(io.BytesIO(raw)).load()
        except Exception as e:
            fail(f"{path}: restricted unpickle of data.pkl failed: {e}")
        if not isinstance(obj, dict):
            fail(f"{path}: top-level pickle object is {type(obj).__name__}, "
                 f"expected dict")
        self.obj = obj
        self._validate_structure()

    def storage_entry_name(self, key):
        return f"{self.prefix}data/{key}"

    def _check_tensor(self, what, t, expect_type):
        if not isinstance(t, TensorRef):
            fail(f"{what}: expected tensor, got {type(t).__name__} {t!r}")
        if t.storage_type != expect_type:
            fail(f"{what}: storage type {t.storage_type}, expected "
                 f"{expect_type} (non-f32 tensors are not converted; "
                 f"refusing to guess a cast)")
        if t.offset < 0 or any(d < 0 for d in t.shape):
            fail(f"{what}: negative offset/shape in {t!r}")
        # Contiguity: stride must be the contiguous stride, except that
        # size-<=1 dims may carry arbitrary stride in torch.
        want = contiguous_strides(t.shape)
        for dim, got_s, want_s in zip(t.shape, t.stride, want):
            if dim > 1 and got_s != want_s:
                fail(f"{what}: non-contiguous tensor shape={t.shape} "
                     f"stride={t.stride}; converter only handles "
                     f"contiguous storages")
        if len(t.stride) != len(t.shape):
            fail(f"{what}: stride rank {len(t.stride)} != shape rank "
                 f"{len(t.shape)}")
        entry = self.storage_entry_name(t.storage_key)
        if entry not in self.entry_sizes:
            fail(f"{what}: storage entry {entry} missing from zip")
        elem = STORAGE_ELEM_SIZE.get(t.storage_type)
        if elem is None:
            fail(f"{what}: unknown storage type {t.storage_type}")
        need = (t.offset + numel(t.shape)) * elem
        have = self.entry_sizes[entry]
        if have < need:
            fail(f"{what}: storage {entry} is {have} bytes, tensor needs "
                 f"{need}")
        if t.storage_numel * elem != have:
            fail(f"{what}: storage descriptor numel {t.storage_numel} "
                 f"({t.storage_numel * elem} bytes) != zip entry size "
                 f"{have} bytes")

    def _validate_structure(self):
        obj = self.obj
        required = {"model", "opt", "step", "tokens_seen", "gen_state",
                    "config"}
        missing = required - set(obj)
        extra = set(obj) - required
        if missing:
            fail(f"checkpoint missing top-level keys: {sorted(missing)}")
        if extra:
            fail(f"checkpoint has unexpected top-level keys: "
                 f"{sorted(extra)} (refusing to silently drop them)")
        if not isinstance(obj["step"], int) or obj["step"] < 0:
            fail(f"step must be a non-negative int, got {obj['step']!r}")
        if not isinstance(obj["tokens_seen"], int) \
                or obj["tokens_seen"] < 0:
            fail(f"tokens_seen must be a non-negative int, got "
                 f"{obj['tokens_seen']!r}")
        cfg = obj["config"]
        if not isinstance(cfg, dict):
            fail("config must be a dict")
        for field in ("arch", "vocab", "d", "layers", "heads", "ffn",
                      "seq_len", "chunk", "max_pos"):
            if field not in cfg:
                fail(f"config missing field {field!r}: {cfg!r}")
        self.config = cfg
        arch = cfg["arch"]
        if arch not in KNOWN_ARCH:
            fail(f"unknown arch {arch!r}; known: {sorted(KNOWN_ARCH)}. "
                 f"Add its (transformer_every, alpha_floor, beta_scale) "
                 f"mapping deliberately instead of guessing.")
        self.transformer_every, self.alpha_floor, self.beta_scale = \
            KNOWN_ARCH[arch]

        model = obj["model"]
        if not isinstance(model, dict) or not model:
            fail("model must be a non-empty dict of tensors")
        # Name mapping: strip torch.compile prefix, keep source order.
        self.params = []  # [(stripped_name, source_name, TensorRef)]
        seen = {}
        for src_name, t in model.items():
            if not isinstance(src_name, str):
                fail(f"model key is not a string: {src_name!r}")
            name = strip_compile_prefix(src_name)
            if name in seen:
                fail(f"duplicate parameter name after stripping "
                     f"_orig_mod.: {name} (from {seen[name]} and "
                     f"{src_name})")
            seen[name] = src_name
            self._check_tensor(f"model[{src_name}]", t, "FloatStorage")
            self.params.append((name, src_name, t))
        # Exact set/shape match against the config-derived expectation.
        expected = dict(expected_params_torch_order(
            cfg, self.transformer_every))
        got = {name: t.shape for name, _, t in self.params}
        miss = sorted(set(expected) - set(got))
        extr = sorted(set(got) - set(expected))
        if miss:
            fail(f"model is missing {len(miss)} expected parameters: "
                 f"{miss[:10]}{'...' if len(miss) > 10 else ''}")
        if extr:
            fail(f"model has {len(extr)} unexpected parameters: "
                 f"{extr[:10]}{'...' if len(extr) > 10 else ''}")
        for name, shape in expected.items():
            if got[name] != shape:
                fail(f"parameter {name}: shape {got[name]} != expected "
                     f"{shape} for config {cfg}")
        self.total_params = sum(numel(t.shape) for _, _, t in self.params)

        # gen_state: ByteStorage 1-D.
        gen = obj["gen_state"]
        self._check_tensor("gen_state", gen, "ByteStorage")
        if len(gen.shape) != 1:
            fail(f"gen_state must be 1-D, got shape {gen.shape}")
        self.gen_state = gen

        # Optimizer: decay-first index mapping.
        opt = obj["opt"]
        if not isinstance(opt, dict) or set(opt) != {"state",
                                                     "param_groups"}:
            fail(f"opt must be a dict with state/param_groups, got "
                 f"{list(opt) if isinstance(opt, dict) else type(opt)}")
        decay = [n for n, _, t in self.params if len(t.shape) >= 2]
        nodecay = [n for n, _, t in self.params if len(t.shape) < 2]
        self.decay_names = decay
        self.nodecay_names = nodecay
        self.index_order = decay + nodecay  # state key i -> this name
        groups = opt["param_groups"]
        if not isinstance(groups, list) or len(groups) != 2:
            fail(f"opt.param_groups must be a list of 2 groups "
                 f"(decay, nodecay), got {groups!r:.200}")
        want_params = [list(range(len(decay))),
                       list(range(len(decay), len(decay) + len(nodecay)))]
        for gi, g in enumerate(groups):
            if not isinstance(g, dict):
                fail(f"param_groups[{gi}] is not a dict")
            if g.get("params") != want_params[gi]:
                fail(f"param_groups[{gi}].params does not match the "
                     f"decay-first construction order "
                     f"({len(want_params[gi])} params expected, got "
                     f"{g.get('params')!r:.200}); refusing to guess the "
                     f"moments mapping")
            for field in ("lr", "betas", "eps", "weight_decay"):
                if field not in g:
                    fail(f"param_groups[{gi}] missing {field!r}")
        self.param_groups = groups
        state = opt["state"]
        if not isinstance(state, dict):
            fail("opt.state must be a dict")
        self.moments = {}  # name -> (step_float, exp_avg ref, exp_avg_sq ref)
        shapes = {n: t.shape for n, _, t in self.params}
        for idx, entry in state.items():
            if not isinstance(idx, int) or not (0 <= idx < len(self.params)):
                fail(f"opt.state key {idx!r} is not a valid parameter "
                     f"index 0..{len(self.params) - 1}")
            name = self.index_order[idx]
            if not isinstance(entry, dict) \
                    or set(entry) != {"step", "exp_avg", "exp_avg_sq"}:
                fail(f"opt.state[{idx}] ({name}) must have exactly "
                     f"step/exp_avg/exp_avg_sq, got "
                     f"{list(entry) if isinstance(entry, dict) else entry!r}")
            step_t = entry["step"]
            self._check_tensor(f"opt.state[{idx}].step", step_t,
                               "FloatStorage")
            if step_t.shape != ():
                fail(f"opt.state[{idx}].step shape {step_t.shape}, "
                     f"expected scalar ()")
            step_val = struct.unpack("<f", self.read_tensor_bytes(step_t))[0]
            for field in ("exp_avg", "exp_avg_sq"):
                t = entry[field]
                self._check_tensor(f"opt.state[{idx}].{field}", t,
                                   "FloatStorage")
                if t.shape != shapes[name]:
                    fail(f"opt.state[{idx}].{field} shape {t.shape} != "
                         f"parameter {name} shape {shapes[name]} "
                         f"(decay-first mapping mismatch?)")
            self.moments[name] = (step_val, entry["exp_avg"],
                                  entry["exp_avg_sq"])
        steps = {s for s, _, _ in self.moments.values()}
        if len(steps) > 1:
            fail(f"optimizer step values disagree across parameters: "
                 f"{sorted(steps)}; refusing to pick one")
        self.opt_step = int(steps.pop()) if steps else None
        if self.opt_step is not None and float(self.opt_step) != \
                next(iter([s for s, _, _ in self.moments.values()])):
            fail("optimizer step is not an integer value")
        self.absent_moments = [n for n, _, _ in self.params
                               if n not in self.moments]

        # Every zip storage entry must be referenced exactly once.
        refs = [t.storage_key for _, _, t in self.params]
        refs.append(gen.storage_key)
        for _, m, v in self.moments.values():
            refs += [m.storage_key, v.storage_key]
        # step tensors too
        for idx in state:
            refs.append(state[idx]["step"].storage_key)
        dup = [k for k, c in collections.Counter(refs).items() if c > 1]
        if dup:
            fail(f"storage keys referenced more than once (aliased "
                 f"tensors not supported): {dup[:10]}")
        in_zip = {n[len(self.prefix) + len("data/"):]
                  for n in self.entry_sizes
                  if n.startswith(self.prefix + "data/")}
        unref = sorted(in_zip - set(refs))
        if unref:
            fail(f"zip contains {len(unref)} unreferenced storage "
                 f"entries: {unref[:10]} (refusing to silently drop)")

    def read_tensor_bytes(self, t):
        """Small tensors only (optimizer step scalars)."""
        entry = self.storage_entry_name(t.storage_key)
        elem = STORAGE_ELEM_SIZE[t.storage_type]
        with self.zip.open(entry) as f:
            data = f.read()
        start = t.offset * elem
        return data[start:start + numel(t.shape) * elem]

    def stream_tensor_to(self, t, out, crc):
        """Copy tensor bytes zip -> out in chunks; returns updated crc."""
        entry = self.storage_entry_name(t.storage_key)
        elem = STORAGE_ELEM_SIZE[t.storage_type]
        remaining = numel(t.shape) * elem
        skip = t.offset * elem
        with self.zip.open(entry) as f:
            while skip > 0:
                chunk = f.read(min(CHUNK, skip))
                if not chunk:
                    fail(f"storage {entry} truncated while skipping "
                         f"offset")
                skip -= len(chunk)
            while remaining > 0:
                chunk = f.read(min(CHUNK, remaining))
                if not chunk:
                    fail(f"storage {entry} truncated: {remaining} bytes "
                         f"missing")
                out.write(chunk)
                crc = binascii.crc32(chunk, crc)
                remaining -= len(chunk)
        return crc


# ----------------------------------------------------------------------
# MFTE writing / reading
# ----------------------------------------------------------------------

class CrcWriter:
    def __init__(self, f):
        self.f = f
        self.crc = 0

    def write(self, data):
        self.f.write(data)
        self.crc = binascii.crc32(data, self.crc)

    def pack(self, fmt, *values):
        self.write(struct.pack(fmt, *values))

    def finish(self):
        self.f.write(struct.pack("<I", self.crc & 0xFFFFFFFF))


def write_mfte_header(w, *, step, tokens_seen, opt_step, arch, cfg,
                      transformer_every, alpha_floor, beta_scale,
                      opt_hyper, gen_state_len, param_count):
    """opt_hyper: dict or None. cfg: model config dict."""
    flags = (1 if opt_hyper is not None else 0) \
        | (2 if gen_state_len is not None else 0)
    w.write(MFTE_MAGIC)
    w.pack("<I", MFTE_VERSION)
    w.pack("<QQQ", step, tokens_seen,
           U64_MAX if opt_step is None else opt_step)
    w.pack("<I", flags)
    arch_b = arch.encode("utf-8")
    w.pack("<I", len(arch_b))
    w.write(arch_b)
    w.pack("<9Q", cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"],
           cfg["ffn"], cfg["seq_len"], cfg["chunk"], cfg["max_pos"],
           transformer_every)
    w.pack("<ff", alpha_floor, beta_scale)
    if opt_hyper is None:
        opt_hyper = dict(lr=0.0, betas=(0.0, 0.0), eps=0.0, wd_decay=0.0,
                         wd_nodecay=0.0, fused=False, decoupled=False)
    w.pack("<6dBB", opt_hyper["lr"], opt_hyper["betas"][0],
           opt_hyper["betas"][1], opt_hyper["eps"], opt_hyper["wd_decay"],
           opt_hyper["wd_nodecay"], 1 if opt_hyper["fused"] else 0,
           1 if opt_hyper["decoupled"] else 0)
    w.pack("<Q", 0 if gen_state_len is None else gen_state_len)
    w.pack("<I", param_count)
    # gen_state bytes follow, written by the caller (streamed).


def write_mfte_entry_header(w, name, shape, moments_present):
    name_b = name.encode("utf-8")
    w.pack("<I", len(name_b))
    w.write(name_b)
    w.pack("<I", len(shape))
    for dim in shape:
        w.pack("<Q", dim)
    w.pack("<B", 1 if moments_present else 0)


class MfteFile:
    """Parsed MFTE: header + entry index (offsets), bytes stay on disk."""

    def __init__(self, path, verify_crc=True):
        self.path = path
        self.file_size = os.path.getsize(path)
        if self.file_size < 4:
            fail(f"{path}: too short to be MFTE")
        if verify_crc:
            self._verify_crc()
        with open(path, "rb") as f:
            self._parse(f)

    def _verify_crc(self):
        crc = 0
        remaining = self.file_size - 4
        with open(self.path, "rb") as f:
            while remaining > 0:
                chunk = f.read(min(CHUNK, remaining))
                if not chunk:
                    fail(f"{self.path}: truncated during CRC check")
                crc = binascii.crc32(chunk, crc)
                remaining -= len(chunk)
            trailer = f.read(4)
        stored = struct.unpack("<I", trailer)[0]
        if (crc & 0xFFFFFFFF) != stored:
            fail(f"{self.path}: MFTE CRC32 mismatch (computed "
                 f"{crc & 0xFFFFFFFF:#010x}, stored {stored:#010x}); "
                 f"file is corrupt or truncated")

    def _parse(self, f):
        def read_exact(n, what):
            data = f.read(n)
            if len(data) != n:
                fail(f"{self.path}: truncated reading {what}")
            return data

        def unpack(fmt, what):
            return struct.unpack(fmt, read_exact(struct.calcsize(fmt), what))

        if read_exact(4, "magic") != MFTE_MAGIC:
            fail(f"{self.path}: bad magic, not an MFTE file")
        (version,) = unpack("<I", "version")
        if version != MFTE_VERSION:
            fail(f"{self.path}: unsupported MFTE version {version}")
        self.step, self.tokens_seen, opt_step = unpack("<QQQ", "header")
        self.opt_step = None if opt_step == U64_MAX else opt_step
        (flags,) = unpack("<I", "flags")
        self.has_opt = bool(flags & 1)
        self.has_gen_state = bool(flags & 2)
        if flags & ~0b11:
            fail(f"{self.path}: unknown MFTE header flags {flags:#x}")
        (arch_len,) = unpack("<I", "arch length")
        if arch_len > 4096:
            fail(f"{self.path}: implausible arch length {arch_len}")
        self.arch = read_exact(arch_len, "arch").decode("utf-8")
        dims = unpack("<9Q", "model config")
        keys = ("vocab", "d", "layers", "heads", "ffn", "seq_len",
                "chunk", "max_pos", "transformer_every")
        self.config = dict(zip(keys, dims))
        self.alpha_floor, self.beta_scale = unpack("<ff", "alpha/beta")
        lr, b1, b2, eps, wd_d, wd_n, fused, decoupled = unpack(
            "<6dBB", "optimizer hyper")
        self.opt_hyper = dict(lr=lr, betas=(b1, b2), eps=eps,
                              wd_decay=wd_d, wd_nodecay=wd_n,
                              fused=bool(fused),
                              decoupled=bool(decoupled))
        (gen_len,) = unpack("<Q", "gen_state length")
        (param_count,) = unpack("<I", "param count")
        self.gen_state_offset = f.tell()
        self.gen_state_len = gen_len if self.has_gen_state else 0
        if not self.has_gen_state and gen_len != 0:
            fail(f"{self.path}: gen_state length {gen_len} but flag unset")
        f.seek(gen_len, io.SEEK_CUR)
        self.entries = []  # dicts with name/shape/offsets/moments flag
        seen = set()
        body_end = self.file_size - 4
        for _ in range(param_count):
            (name_len,) = unpack("<I", "entry name length")
            if name_len == 0 or name_len > 4096:
                fail(f"{self.path}: implausible parameter name length "
                     f"{name_len}")
            name = read_exact(name_len, "entry name").decode("utf-8")
            if name in seen:
                fail(f"{self.path}: duplicate parameter {name}")
            seen.add(name)
            (ndim,) = unpack("<I", "entry ndim")
            if ndim > 8:
                fail(f"{self.path}: parameter {name} ndim {ndim} > 8")
            shape = tuple(unpack(f"<{ndim}Q", "entry shape")) if ndim else ()
            (eflags,) = unpack("<B", "entry flags")
            if eflags & ~1:
                fail(f"{self.path}: parameter {name} unknown entry "
                     f"flags {eflags:#x}")
            moments = bool(eflags & 1)
            nbytes = numel(shape) * 4
            weight_off = f.tell()
            m_off = weight_off + nbytes if moments else None
            v_off = m_off + nbytes if moments else None
            end = weight_off + nbytes * (3 if moments else 1)
            if end > body_end:
                fail(f"{self.path}: parameter {name} data overruns file "
                     f"(ends {end}, body ends {body_end})")
            self.entries.append(dict(name=name, shape=shape,
                                     moments=moments,
                                     weight_off=weight_off,
                                     m_off=m_off, v_off=v_off,
                                     nbytes=nbytes))
            f.seek(end)
        if f.tell() != body_end:
            fail(f"{self.path}: {body_end - f.tell()} trailing bytes "
                 f"after last entry (before CRC trailer)")
        self.total_params = sum(numel(e["shape"]) for e in self.entries)
        self.absent_moments = [e["name"] for e in self.entries
                               if not e["moments"]]

    def validate_expected(self):
        cfg = {k: self.config[k] for k in
               ("vocab", "d", "layers", "heads", "ffn", "seq_len",
                "chunk", "max_pos")}
        expected = dict(expected_params_torch_order(
            cfg, self.config["transformer_every"]))
        got = {e["name"]: e["shape"] for e in self.entries}
        miss = sorted(set(expected) - set(got))
        extr = sorted(set(got) - set(expected))
        if miss:
            fail(f"{self.path}: missing {len(miss)} expected parameters: "
                 f"{miss[:10]}{'...' if len(miss) > 10 else ''}")
        if extr:
            fail(f"{self.path}: {len(extr)} unexpected parameters: "
                 f"{extr[:10]}{'...' if len(extr) > 10 else ''}")
        for name, shape in expected.items():
            if got[name] != shape:
                fail(f"{self.path}: parameter {name} shape {got[name]} "
                     f"!= expected {shape}")

    def stream_range_to(self, offset, nbytes, out):
        with open(self.path, "rb") as f:
            f.seek(offset)
            remaining = nbytes
            while remaining > 0:
                chunk = f.read(min(CHUNK, remaining))
                if not chunk:
                    fail(f"{self.path}: truncated at offset {offset}")
                out.write(chunk)
                remaining -= len(chunk)


# ----------------------------------------------------------------------
# inspect
# ----------------------------------------------------------------------

def cmd_inspect(args):
    path = args.input
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == MFTE_MAGIC:
        m = MfteFile(path)
        print(f"MFTE v{MFTE_VERSION}  {path}  ({m.file_size} bytes, CRC ok)")
        print(f"  step={m.step} tokens_seen={m.tokens_seen} "
              f"opt_step={m.opt_step}")
        print(f"  arch={m.arch} config={m.config} "
              f"alpha_floor={m.alpha_floor} beta_scale={m.beta_scale}")
        print(f"  opt_hyper={m.opt_hyper} has_opt={m.has_opt} "
              f"gen_state={'%d bytes' % m.gen_state_len if m.has_gen_state else 'absent'}")
        present = len(m.entries) - len(m.absent_moments)
        print(f"  parameters={len(m.entries)} total_params="
              f"{m.total_params} moments present={present}/"
              f"{len(m.entries)} absent={m.absent_moments}")
        if args.verbose:
            for e in m.entries:
                print(f"    {e['name']} {e['shape']} "
                      f"moments={'yes' if e['moments'] else 'ABSENT'}")
        return 0
    if magic == MFCK_MAGIC:
        info = parse_mfck(path)
        print(f"MFCK v{info['version']}  {path}  "
              f"({os.path.getsize(path)} bytes, CRC ok)")
        print(f"  step={info['step']} tokens_seen={info['tokens_seen']} "
              f"rng_state={info['rng_state']}")
        print(f"  train_config={info['train']}")
        print(f"  model_config={info['model']}")
        gen = info.get("gen_state")
        print(f"  torch gen_state: "
              f"{'%d bytes preserved (MFEX)' % gen['len'] if gen else 'absent'}")
        print(f"  tensors={len(info['tensors'])} total_params="
              f"{sum(numel(t['shape']) for t in info['tensors'])} "
              f"opt groups: decay step={info['groups'][0]['step']} "
              f"n={len(info['groups'][0]['moments'])}, nodecay "
              f"step={info['groups'][1]['step']} "
              f"n={len(info['groups'][1]['moments'])}")
        if args.verbose:
            for t in info["tensors"]:
                print(f"    {t['name']} {t['shape']}")
        return 0
    ck = TorchCkpt(path)
    cfg = ck.config
    print(f"torch checkpoint  {path}  "
          f"({os.path.getsize(path)} bytes, "
          f"{len(ck.entry_sizes)} zip entries, prefix {ck.prefix!r})")
    print(f"  step={ck.obj['step']} tokens_seen={ck.obj['tokens_seen']} "
          f"opt_step={ck.opt_step}")
    print(f"  config={cfg}")
    print(f"  transformer_every={ck.transformer_every} "
          f"alpha_floor={ck.alpha_floor} beta_scale={ck.beta_scale} "
          f"(from arch mapping)")
    stripped = sum(1 for n, s, _ in ck.params if n != s)
    print(f"  parameters={len(ck.params)} total_params={ck.total_params} "
          f"({stripped} names carry _orig_mod. prefix)")
    print(f"  decay group={len(ck.decay_names)} params, "
          f"nodecay group={len(ck.nodecay_names)} params")
    for gi, g in enumerate(ck.param_groups):
        print(f"  param_groups[{gi}]: lr={g['lr']} betas={g['betas']} "
              f"eps={g['eps']} weight_decay={g['weight_decay']} "
              f"fused={g.get('fused')} "
              f"decoupled_weight_decay={g.get('decoupled_weight_decay')} "
              f"params={len(g['params'])}")
    print(f"  moments present={len(ck.moments)}/{len(ck.params)} "
          f"absent={ck.absent_moments}")
    print(f"  gen_state: ByteStorage {ck.gen_state.shape} "
          f"loc={ck.gen_state.location}")
    locs = collections.Counter(t.location for _, _, t in ck.params)
    print(f"  weight storage locations: {dict(locs)}")
    if args.verbose:
        for name, src, t in ck.params:
            print(f"    {name} {t.shape} "
                  f"moments={'yes' if name in ck.moments else 'ABSENT'}"
                  f"{'' if name == src else f'  (source: {src})'}")
    return 0


# ----------------------------------------------------------------------
# export: ckpt.pt -> MFTE
# ----------------------------------------------------------------------

def cmd_export(args):
    ck = TorchCkpt(args.input)
    g0, g1 = ck.param_groups
    opt_hyper = dict(
        lr=float(g0["lr"]), betas=(float(g0["betas"][0]),
                                   float(g0["betas"][1])),
        eps=float(g0["eps"]), wd_decay=float(g0["weight_decay"]),
        wd_nodecay=float(g1["weight_decay"]),
        fused=bool(g0.get("fused", False)),
        decoupled=bool(g0.get("decoupled_weight_decay", False)))
    if float(g1["lr"]) != opt_hyper["lr"] \
            or tuple(map(float, g1["betas"])) != opt_hyper["betas"] \
            or float(g1["eps"]) != opt_hyper["eps"]:
        fail("param_groups disagree on lr/betas/eps; MFTE stores one "
             "optimizer hyper set -- refusing to drop the difference")
    tmp = args.output + ".tmp"
    with open(tmp, "wb") as f:
        w = CrcWriter(f)
        write_mfte_header(
            w, step=ck.obj["step"], tokens_seen=ck.obj["tokens_seen"],
            opt_step=ck.opt_step, arch=ck.config["arch"], cfg=ck.config,
            transformer_every=ck.transformer_every,
            alpha_floor=ck.alpha_floor, beta_scale=ck.beta_scale,
            opt_hyper=opt_hyper, gen_state_len=numel(ck.gen_state.shape),
            param_count=len(ck.params))
        w.crc = ck.stream_tensor_to(ck.gen_state, f, w.crc)
        for name, _src, t in ck.params:
            moments = ck.moments.get(name)
            write_mfte_entry_header(w, name, t.shape, moments is not None)
            w.crc = ck.stream_tensor_to(t, f, w.crc)
            if moments is not None:
                _step, m, v = moments
                w.crc = ck.stream_tensor_to(m, f, w.crc)
                w.crc = ck.stream_tensor_to(v, f, w.crc)
        w.finish()
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, args.output)
    print(f"exported {args.input} -> {args.output} "
          f"({os.path.getsize(args.output)} bytes)")
    print(f"  step={ck.obj['step']} tokens_seen={ck.obj['tokens_seen']} "
          f"opt_step={ck.opt_step} parameters={len(ck.params)} "
          f"total_params={ck.total_params}")
    print(f"  moments {len(ck.moments)}/{len(ck.params)} present; "
          f"absent (recorded, not zero-filled): {ck.absent_moments}")
    return 0


# ----------------------------------------------------------------------
# import: MFTE -> ckpt.pt (hand-written torch zip)
# ----------------------------------------------------------------------

class _PickleWriter:
    """Minimal protocol-2 pickle emitter for the exact structures a
    torch checkpoint contains. No memoization (nothing is shared except
    storage descriptors, which are persistent_ids)."""

    def __init__(self):
        self.buf = io.BytesIO()
        self.buf.write(b"\x80\x02")  # PROTO 2

    def raw(self, data):
        self.buf.write(data)

    def none(self):
        self.raw(b"N")

    def boolean(self, v):
        self.raw(b"\x88" if v else b"\x89")

    def integer(self, v):
        if 0 <= v < 256:
            self.raw(b"K" + struct.pack("<B", v))          # BININT1
        elif 0 <= v < 65536:
            self.raw(b"M" + struct.pack("<H", v))          # BININT2
        elif -2**31 <= v < 2**31:
            self.raw(b"J" + struct.pack("<i", v))          # BININT
        else:
            # LONG1: length-prefixed two's-complement little-endian
            nbytes = max(1, (v.bit_length() + 8) // 8)
            self.raw(b"\x8a" + struct.pack("<B", nbytes)
                     + v.to_bytes(nbytes, "little", signed=True))

    def float64(self, v):
        self.raw(b"G" + struct.pack(">d", v))              # BINFLOAT

    def string(self, s):
        data = s.encode("utf-8")
        self.raw(b"X" + struct.pack("<I", len(data)) + data)  # BINUNICODE

    def global_ref(self, module, name):
        self.raw(b"c" + module.encode() + b"\n" + name.encode() + b"\n")

    def tuple_of(self, emit_items):
        items = list(emit_items)
        if len(items) == 0:
            self.raw(b")")                                  # EMPTY_TUPLE
            return
        self.raw(b"(")                                      # MARK
        for emit in items:
            emit()
        self.raw(b"t")                                      # TUPLE

    def list_of(self, emit_items):
        items = list(emit_items)
        self.raw(b"]")                                      # EMPTY_LIST
        if items:
            self.raw(b"(")
            for emit in items:
                emit()
            self.raw(b"e")                                  # APPENDS

    def dict_of(self, pairs, ordered=False):
        if ordered:
            self.global_ref("collections", "OrderedDict")
            self.raw(b")R")                                 # () REDUCE
        else:
            self.raw(b"}")                                  # EMPTY_DICT
        pairs = list(pairs)
        if pairs:
            self.raw(b"(")
            for emit_key, emit_value in pairs:
                emit_key()
                emit_value()
            self.raw(b"u")                                  # SETITEMS

    def storage_persid(self, storage_type, key, location, storage_numel):
        # ('storage', torch.<Type>, key, location, numel) + BINPERSID
        self.tuple_of([
            lambda: self.string("storage"),
            lambda: self.global_ref("torch", storage_type),
            lambda: self.string(key),
            lambda: self.string(location),
            lambda: self.integer(storage_numel),
        ])
        self.raw(b"Q")                                      # BINPERSID

    def tensor(self, storage_type, key, location, shape):
        # torch._utils._rebuild_tensor_v2(storage, offset, size, stride,
        #                                 requires_grad, backward_hooks)
        stride = contiguous_strides(shape)
        self.global_ref("torch._utils", "_rebuild_tensor_v2")
        self.tuple_of([
            lambda: self.storage_persid(storage_type, key, location,
                                        numel(shape)),
            lambda: self.integer(0),
            lambda: self.tuple_of(
                [lambda d=d: self.integer(d) for d in shape]),
            lambda: self.tuple_of(
                [lambda s=s: self.integer(s) for s in stride]),
            lambda: self.boolean(False),
            lambda: self.dict_of([], ordered=True),
        ])
        self.raw(b"R")                                      # REDUCE

    def finish(self):
        self.raw(b".")                                      # STOP
        return self.buf.getvalue()


def cmd_import(args):
    m = MfteFile(args.input)
    m.validate_expected()
    if not m.has_opt:
        fail(f"{args.input}: MFTE has no optimizer state; refusing to "
             f"fabricate one for rollback")
    if m.opt_step is None:
        fail(f"{args.input}: MFTE opt_step absent but optimizer present")
    cfg = {k: m.config[k] for k in ("vocab", "d", "layers", "heads",
                                    "ffn", "seq_len", "chunk", "max_pos")}
    # Canonical PyTorch definition order (optimizer position mapping).
    order = [name for name, _ in expected_params_torch_order(
        cfg, m.config["transformer_every"])]
    by_name = {e["name"]: e for e in m.entries}
    entries = [by_name[n] for n in order]
    decay = [e for e in entries if len(e["shape"]) >= 2]
    nodecay = [e for e in entries if len(e["shape"]) < 2]
    index_of = {e["name"]: i for i, e in enumerate(decay + nodecay)}

    # Allocate storage keys: model weights (torch order), then per
    # present state in decay-first index order (step, exp_avg,
    # exp_avg_sq), then gen_state last -- mirroring the original layout.
    next_key = 0
    weight_key = {}
    for e in entries:
        weight_key[e["name"]] = str(next_key)
        next_key += 1
    state_keys = {}  # name -> (step_key, m_key, v_key)
    for e in decay + nodecay:
        if e["moments"]:
            state_keys[e["name"]] = (str(next_key), str(next_key + 1),
                                     str(next_key + 2))
            next_key += 3
    gen_key = str(next_key) if m.has_gen_state else None
    if gen_key is not None:
        next_key += 1

    prefix = args.archive_name.rstrip("/") + "/"
    location = args.location

    def model_name(name):
        return add_compile_prefix(name) if args.orig_mod else name

    hyper = m.opt_hyper

    def group_dict(wd, group_entries):
        pairs = [
            ("weight_decay", lambda: pw.float64(wd)),
            ("lr", lambda: pw.float64(hyper["lr"])),
            ("betas", lambda: pw.tuple_of([
                lambda: pw.float64(hyper["betas"][0]),
                lambda: pw.float64(hyper["betas"][1])])),
            ("eps", lambda: pw.float64(hyper["eps"])),
            ("amsgrad", lambda: pw.boolean(False)),
            ("maximize", lambda: pw.boolean(False)),
            ("foreach", lambda: pw.none()),
            ("capturable", lambda: pw.boolean(False)),
            ("differentiable", lambda: pw.boolean(False)),
            ("fused", lambda: pw.boolean(hyper["fused"])),
            ("decoupled_weight_decay",
             lambda: pw.boolean(hyper["decoupled"])),
            ("params", lambda: pw.list_of(
                [lambda i=index_of[e["name"]]: pw.integer(i)
                 for e in group_entries])),
        ]
        return lambda: pw.dict_of(
            [(lambda k=k: pw.string(k), v) for k, v in pairs])

    pw = _PickleWriter()
    model_pairs = []
    for e in entries:
        model_pairs.append((
            lambda n=model_name(e["name"]): pw.string(n),
            lambda e=e: pw.tensor("FloatStorage", weight_key[e["name"]],
                                  location, e["shape"])))
    state_pairs = []
    for e in decay + nodecay:
        if not e["moments"]:
            continue  # absent stays absent, exactly as the original
        sk, mk, vk = state_keys[e["name"]]
        state_pairs.append((
            lambda i=index_of[e["name"]]: pw.integer(i),
            lambda e=e, sk=sk, mk=mk, vk=vk: pw.dict_of([
                (lambda: pw.string("step"),
                 lambda: pw.tensor("FloatStorage", sk, location, ())),
                (lambda: pw.string("exp_avg"),
                 lambda: pw.tensor("FloatStorage", mk, location,
                                   e["shape"])),
                (lambda: pw.string("exp_avg_sq"),
                 lambda: pw.tensor("FloatStorage", vk, location,
                                   e["shape"])),
            ])))
    config_pairs = [
        (lambda: pw.string("arch"), lambda: pw.string(m.arch)),
    ] + [
        (lambda k=k: pw.string(k), lambda v=cfg[k]: pw.integer(v))
        for k in ("vocab", "d", "layers", "heads", "ffn", "seq_len",
                  "chunk", "max_pos")
    ]
    top_pairs = [
        (lambda: pw.string("model"),
         lambda: pw.dict_of(model_pairs, ordered=True)),
        (lambda: pw.string("opt"),
         lambda: pw.dict_of([
             (lambda: pw.string("state"),
              lambda: pw.dict_of(state_pairs)),
             (lambda: pw.string("param_groups"),
              lambda: pw.list_of([
                  group_dict(hyper["wd_decay"], decay),
                  group_dict(hyper["wd_nodecay"], nodecay)])),
         ])),
        (lambda: pw.string("step"), lambda: pw.integer(m.step)),
        (lambda: pw.string("tokens_seen"),
         lambda: pw.integer(m.tokens_seen)),
    ]
    if gen_key is not None:
        top_pairs.append((
            lambda: pw.string("gen_state"),
            lambda: pw.tensor("ByteStorage", gen_key, "cpu",
                              (m.gen_state_len,))))
    else:
        # No gen_state in MFTE (e.g. from MFCK): emit an empty byte
        # tensor rather than dropping the key bakeoff expects. This is
        # a fresh RNG state on rollback -- documented, not equivalent.
        gen_key = str(next_key)
        top_pairs.append((
            lambda: pw.string("gen_state"),
            lambda k=gen_key: pw.tensor("ByteStorage", k, "cpu", (0,))))
        next_key += 1
    top_pairs.append((lambda: pw.string("config"),
                      lambda: pw.dict_of(config_pairs)))
    pw.dict_of(top_pairs)
    data_pkl = pw.finish()

    tmp = args.output + ".tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr(prefix + "data.pkl", data_pkl)
        z.writestr(prefix + ".format_version", b"1")
        z.writestr(prefix + ".storage_alignment", b"64")
        z.writestr(prefix + "byteorder", b"little")
        z.writestr(prefix + "version", b"3\n")
        # Deterministic stand-in for torch's serialization id.
        sid = str(abs(binascii.crc32(data_pkl)) * 10**30 + m.step)[:40]
        z.writestr(prefix + ".data/serialization_id", sid.encode())
        for e in entries:
            with z.open(prefix + "data/" + weight_key[e["name"]],
                        "w", force_zip64=True) as out:
                m.stream_range_to(e["weight_off"], e["nbytes"], out)
        step_bytes = struct.pack("<f", float(m.opt_step))
        for e in decay + nodecay:
            if not e["moments"]:
                continue
            sk, mk, vk = state_keys[e["name"]]
            z.writestr(prefix + "data/" + sk, step_bytes)
            with z.open(prefix + "data/" + mk, "w",
                        force_zip64=True) as out:
                m.stream_range_to(e["m_off"], e["nbytes"], out)
            with z.open(prefix + "data/" + vk, "w",
                        force_zip64=True) as out:
                m.stream_range_to(e["v_off"], e["nbytes"], out)
        with z.open(prefix + "data/" + gen_key, "w",
                    force_zip64=True) as out:
            if m.has_gen_state:
                m.stream_range_to(m.gen_state_offset, m.gen_state_len, out)
    os.replace(tmp, args.output)
    print(f"imported {args.input} -> {args.output} "
          f"({os.path.getsize(args.output)} bytes, {next_key} storages)")
    print(f"  step={m.step} tokens_seen={m.tokens_seen} "
          f"opt_step={m.opt_step} parameters={len(entries)} "
          f"moments {len(state_keys)}/{len(entries)} present; "
          f"absent (no state entry): {m.absent_moments}")
    print(f"  _orig_mod. prefix: {'restored' if args.orig_mod else 'omitted'}"
          f"; storage location: {location}")
    print("  NOTE: hand-written torch zip; not verified with torch.load "
          "on this machine (no torch). Re-parse with `inspect` and "
          "verify on a torch machine before a real rollback.")
    return 0


# ----------------------------------------------------------------------
# MFCK parsing + from-mfck (rollback chain: MFCK -> MFTE -> ckpt.pt)
# ----------------------------------------------------------------------

def parse_mfck(path):
    """Parse MoreLFlow MFCK (src/train.rs) into header + index offsets."""
    size = os.path.getsize(path)
    if size < 12:
        fail(f"{path}: too short to be MFCK")
    crc = 0
    remaining = size - 4
    with open(path, "rb") as f:
        while remaining > 0:
            chunk = f.read(min(CHUNK, remaining))
            if not chunk:
                fail(f"{path}: truncated during CRC check")
            crc = binascii.crc32(chunk, crc)
            remaining -= len(chunk)
        stored = struct.unpack("<I", f.read(4))[0]
    if (crc & 0xFFFFFFFF) != stored:
        fail(f"{path}: MFCK CRC32 mismatch (computed "
             f"{crc & 0xFFFFFFFF:#010x}, stored {stored:#010x})")
    body_end = size - 4
    with open(path, "rb") as f:
        def read_exact(n, what):
            data = f.read(n)
            if len(data) != n:
                fail(f"{path}: truncated reading {what}")
            return data

        def unpack(fmt, what):
            return struct.unpack(fmt, read_exact(struct.calcsize(fmt), what))

        if read_exact(4, "magic") != MFCK_MAGIC:
            fail(f"{path}: bad magic, not an MFCK file")
        (version,) = unpack("<I", "version")
        if version != 1:
            fail(f"{path}: unsupported MFCK version {version}")
        step, tokens_seen, rng_state = unpack("<QQQ", "header")
        lr, warmup, min_ratio, wd, b1, b2, eps, clip = unpack(
            "<fQffffff", "train config")
        micro, accum, seq, max_steps, total_tokens, seed = unpack(
            "<6Q", "train config")
        (bf16,) = unpack("<B", "bf16")
        dims = unpack("<8Q", "model config")
        alpha_floor, beta_scale = unpack("<ff", "alpha/beta")
        (model_seed,) = unpack("<Q", "model seed")
        model = dict(zip(("vocab", "d", "layers", "heads", "ffn",
                          "chunk", "max_pos", "transformer_every"), dims))
        model.update(alpha_floor=alpha_floor, beta_scale=beta_scale,
                     seed=model_seed)
        train = dict(lr=lr, warmup=warmup, min_lr_ratio=min_ratio,
                     weight_decay=wd, betas=(b1, b2), eps=eps,
                     grad_clip=clip, micro_batch=micro, accum=accum,
                     seq_len=seq,
                     max_steps=None if max_steps == U64_MAX else max_steps,
                     total_tokens=None if total_tokens == U64_MAX
                     else total_tokens,
                     seed=seed, bf16=bool(bf16))
        (count,) = unpack("<I", "tensor count")
        tensors = []
        for _ in range(count):
            (name_len,) = unpack("<I", "tensor name length")
            name = read_exact(name_len, "tensor name").decode("utf-8")
            (ndim,) = unpack("<I", "tensor ndim")
            shape = tuple(unpack(f"<{ndim}Q", "tensor shape")) if ndim \
                else ()
            off = f.tell()
            nbytes = numel(shape) * 4
            if off + nbytes > body_end:
                fail(f"{path}: tensor {name} overruns file")
            tensors.append(dict(name=name, shape=shape, off=off,
                                nbytes=nbytes))
            f.seek(off + nbytes)
        groups = []
        for _ in range(2):
            (gstep,) = unpack("<Q", "optimizer step")
            (gcount,) = unpack("<I", "optimizer count")
            moments = []
            for _ in range(gcount):
                (n,) = unpack("<Q", "moment numel")
                m_off = f.tell()
                v_off = m_off + n * 4
                if v_off + n * 4 > body_end:
                    fail(f"{path}: optimizer moments overrun file")
                moments.append(dict(numel=n, m_off=m_off, v_off=v_off))
                f.seek(v_off + n * 4)
            groups.append(dict(step=gstep, moments=moments))
        # Optional MFEX extension: preserved torch gen_state.
        gen_state = None
        if f.tell() < body_end:
            if read_exact(4, "extension magic") != b"MFEX":
                fail(f"{path}: trailing bytes after MFCK body are not "
                     f"an MFEX extension")
            (ext_version,) = unpack("<I", "extension version")
            if ext_version != 1:
                fail(f"{path}: unsupported MFCK extension version "
                     f"{ext_version}")
            (gen_len,) = unpack("<Q", "gen_state length")
            gen_off = f.tell()
            if gen_off + gen_len > body_end:
                fail(f"{path}: MFEX gen_state overruns file")
            gen_state = dict(offset=gen_off, len=gen_len)
            f.seek(gen_off + gen_len)
        if f.tell() != body_end:
            fail(f"{path}: {body_end - f.tell()} trailing bytes in MFCK")
    return dict(version=version, step=step, tokens_seen=tokens_seen,
                rng_state=rng_state, train=train, model=model,
                tensors=tensors, groups=groups, gen_state=gen_state)


def _range_all_zero(path, offset, nbytes):
    with open(path, "rb") as f:
        f.seek(offset)
        remaining = nbytes
        while remaining > 0:
            chunk = f.read(min(CHUNK, remaining))
            if not chunk:
                fail(f"{path}: truncated at offset {offset}")
            if any(chunk):
                return False
            remaining -= len(chunk)
    return True


def _stream_file_range(src_path, offset, nbytes, out, crc):
    with open(src_path, "rb") as f:
        f.seek(offset)
        remaining = nbytes
        while remaining > 0:
            chunk = f.read(min(CHUNK, remaining))
            if not chunk:
                fail(f"{src_path}: truncated at offset {offset}")
            out.write(chunk)
            crc = binascii.crc32(chunk, crc)
            remaining -= len(chunk)
    return crc


def cmd_from_mfck(args):
    info = parse_mfck(args.input)
    model, train = info["model"], info["train"]
    cfg = dict(vocab=model["vocab"], d=model["d"], layers=model["layers"],
               heads=model["heads"], ffn=model["ffn"],
               seq_len=train["seq_len"], chunk=model["chunk"],
               max_pos=model["max_pos"])
    expected = dict(expected_params_torch_order(
        cfg, model["transformer_every"]))
    got = {t["name"]: t["shape"] for t in info["tensors"]}
    if set(got) != set(expected) or any(got[n] != s for n, s in
                                        expected.items()):
        miss = sorted(set(expected) - set(got))
        extr = sorted(set(got) - set(expected))
        bad = [n for n in expected if n in got and got[n] != expected[n]]
        fail(f"{args.input}: MFCK tensors do not match expected set "
             f"for its model config (missing={miss[:5]} extra={extr[:5]} "
             f"shape-mismatch={bad[:5]})")
    # Moments map by ndim grouping in MFCK tensor order (Rust
    # named_parameters order -- the order the groups were built in).
    decay = [t for t in info["tensors"] if len(t["shape"]) >= 2]
    nodecay = [t for t in info["tensors"] if len(t["shape"]) < 2]
    for gi, group_tensors in enumerate((decay, nodecay)):
        moments = info["groups"][gi]["moments"]
        if len(moments) != len(group_tensors):
            fail(f"{args.input}: optimizer group {gi} has "
                 f"{len(moments)} moment pairs for "
                 f"{len(group_tensors)} parameters")
        for t, mo in zip(group_tensors, moments):
            if mo["numel"] != numel(t["shape"]):
                fail(f"{args.input}: moments for {t['name']} have "
                     f"{mo['numel']} elements, parameter has "
                     f"{numel(t['shape'])}")
    if info["groups"][0]["step"] != info["groups"][1]["step"]:
        fail(f"{args.input}: optimizer group steps disagree "
             f"({info['groups'][0]['step']} vs "
             f"{info['groups'][1]['step']})")
    opt_step = info["groups"][0]["step"]
    moment_of = {}
    for gi, group_tensors in enumerate((decay, nodecay)):
        for t, mo in zip(group_tensors, info["groups"][gi]["moments"]):
            moment_of[t["name"]] = mo
    # wa.weight: no gradient in either implementation, moments stay
    # zero. Restore PyTorch absence when (and only when) they are zero;
    # nonzero wa moments would be real state and are kept present.
    absent = []
    for t in info["tensors"]:
        if t["name"].endswith(".wa.weight"):
            mo = moment_of[t["name"]]
            if _range_all_zero(args.input, mo["m_off"], t["nbytes"]) \
                    and _range_all_zero(args.input, mo["v_off"],
                                        t["nbytes"]):
                absent.append(t["name"])
    arch = "delta2-hybrid2-decayaf" if model["transformer_every"] == 2 \
        else f"morel-transformer-every-{model['transformer_every']}"
    # MFCK stores the schedule peak lr; MFTE opt lr is lr-at-save.
    # Recompute it from the stored schedule (train.rs LrScheduler).
    total_steps = None
    if train["total_tokens"] is not None:
        total_steps = train["total_tokens"] // (
            train["micro_batch"] * train["accum"] * train["seq_len"])
    if train["max_steps"] is not None:
        total_steps = train["max_steps"] if total_steps is None \
            else min(total_steps, train["max_steps"])
    step = info["step"]
    if step < train["warmup"]:
        lr_at_save = train["lr"] * (step + 1) / train["warmup"]
    elif total_steps is None:
        lr_at_save = train["lr"]
    else:
        denom = max(1, total_steps - train["warmup"])
        p = min(1.0, (step - train["warmup"]) / denom)
        cos = 0.5 * (1.0 + math.cos(math.pi * p))
        lr_at_save = train["lr"] * (train["min_lr_ratio"]
                                    + (1 - train["min_lr_ratio"]) * cos)
    opt_hyper = dict(lr=float(lr_at_save),
                     betas=(float(train["betas"][0]),
                            float(train["betas"][1])),
                     eps=float(train["eps"]),
                     wd_decay=float(train["weight_decay"]),
                     wd_nodecay=0.0, fused=True, decoupled=True)
    tmp = args.output + ".tmp"
    with open(tmp, "wb") as f:
        w = CrcWriter(f)
        write_mfte_header(
            w, step=step, tokens_seen=info["tokens_seen"],
            opt_step=opt_step, arch=arch, cfg=cfg,
            transformer_every=model["transformer_every"],
            alpha_floor=model["alpha_floor"],
            beta_scale=model["beta_scale"], opt_hyper=opt_hyper,
            gen_state_len=(info["gen_state"]["len"]
                           if info.get("gen_state") else None),
            param_count=len(info["tensors"]))
        if info.get("gen_state"):
            w.crc = _stream_file_range(args.input,
                                       info["gen_state"]["offset"],
                                       info["gen_state"]["len"], f, w.crc)
        for t in info["tensors"]:
            present = t["name"] not in absent
            write_mfte_entry_header(w, t["name"], t["shape"], present)
            w.crc = _stream_file_range(args.input, t["off"], t["nbytes"],
                                       f, w.crc)
            if present:
                mo = moment_of[t["name"]]
                w.crc = _stream_file_range(args.input, mo["m_off"],
                                           t["nbytes"], f, w.crc)
                w.crc = _stream_file_range(args.input, mo["v_off"],
                                           t["nbytes"], f, w.crc)
        w.finish()
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, args.output)
    print(f"converted {args.input} -> {args.output} "
          f"({os.path.getsize(args.output)} bytes)")
    print(f"  step={step} tokens_seen={info['tokens_seen']} "
          f"opt_step={opt_step} parameters={len(info['tensors'])} "
          f"arch={arch}")
    print(f"  moments absent (zero wa restored to PyTorch absence): "
          f"{absent}")
    if info.get("gen_state"):
        print(f"  gen_state: {info['gen_state']['len']} bytes preserved "
              f"verbatim from MFCK MFEX extension (rollback restores "
              f"the exact torch RNG state at import time)")
    else:
        print("  gen_state: absent (native MFCK; rollback starts a "
              "fresh torch RNG state)")
    print(f"  opt lr at save recomputed from MFCK schedule: "
          f"{lr_at_save:.6e} (peak {train['lr']:.6e})")
    return 0


# ----------------------------------------------------------------------
# make-tiny: synthetic MFTE with known weights/moments for chain tests
# ----------------------------------------------------------------------

def cmd_make_tiny(args):
    cfg = dict(vocab=64, d=32, layers=2, heads=4, ffn=64, seq_len=16,
               chunk=4, max_pos=128)
    transformer_every, alpha_floor, beta_scale = KNOWN_ARCH[
        "delta2-hybrid2-decayaf"]
    params = expected_params_torch_order(cfg, transformer_every)

    def weight_value(name, i):
        # Deterministic known values, small enough for a finite loss.
        # Norm weights near 1, taps 1/3, wa/ww/walpha/wg exactly zero
        # (decayaf init), everything else a fixed pseudo-random pattern.
        if name.endswith("norm.w") or name == "last.w" \
                or name.endswith("post.w"):
            return 1.0 + 0.001 * ((i % 7) - 3)
        if name.endswith(".taps"):
            return 1.0 / 3.0
        if name.endswith((".wa.weight", ".ww.weight", ".walpha.weight",
                          ".wg.weight")):
            return 0.0
        return 0.02 * math.sin(0.6180339887 * (i + 1)
                               + 1.7 * len(name)) \
            + 0.005 * math.cos(0.318309886 * (i + 3))

    def moment_value(kind, i):
        base = 1e-4 if kind == "m" else 1e-6
        return base * (1.0 + 0.1 * ((i * 37) % 11))

    opt_hyper = dict(lr=5.5e-4, betas=(0.9, 0.95), eps=1e-8,
                     wd_decay=0.1, wd_nodecay=0.0, fused=True,
                     decoupled=True)
    gen_state = bytes((i * 31 + 7) % 256 for i in range(5056))
    tmp = args.output + ".tmp"
    with open(tmp, "wb") as f:
        w = CrcWriter(f)
        write_mfte_header(
            w, step=args.step, tokens_seen=args.step * 2 * 2 * 16,
            opt_step=args.step, arch="delta2-hybrid2-decayaf", cfg=cfg,
            transformer_every=transformer_every,
            alpha_floor=alpha_floor, beta_scale=beta_scale,
            opt_hyper=opt_hyper, gen_state_len=len(gen_state),
            param_count=len(params))
        w.write(gen_state)
        for name, shape in params:
            absent = name.endswith(".wa.weight")
            write_mfte_entry_header(w, name, shape, not absent)
            n = numel(shape)
            w.write(struct.pack(f"<{n}f",
                                *[weight_value(name, i)
                                  for i in range(n)]))
            if not absent:
                w.write(struct.pack(f"<{n}f",
                                    *[moment_value("m", i)
                                      for i in range(n)]))
                w.write(struct.pack(f"<{n}f",
                                    *[moment_value("v", i)
                                      for i in range(n)]))
        w.finish()
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, args.output)
    total = sum(numel(s) for _, s in params)
    print(f"wrote tiny synthetic MFTE {args.output} "
          f"({os.path.getsize(args.output)} bytes, {len(params)} params, "
          f"{total} total, step={args.step})")
    print("  config: vocab=64 d=32 layers=2 heads=4 ffn=64 seq_len=16 "
          "chunk=4 (MoreLFlashConfig::tiny())")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect", help="print checkpoint structure")
    p.add_argument("input")
    p.add_argument("--verbose", action="store_true",
                   help="list every parameter")
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("export", help="ckpt.pt -> MFTE")
    p.add_argument("input")
    p.add_argument("output")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("import", help="MFTE -> ckpt.pt (rollback)")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--orig-mod", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="restore blocks.{i}._orig_mod. prefix "
                        "(default: on, matching the compiled bakeoff "
                        "checkpoint; use --no-orig-mod if the loading "
                        "model is not torch.compiled)")
    p.add_argument("--archive-name", default="ckpt.pt",
                   help="zip archive prefix (default ckpt.pt)")
    p.add_argument("--location", default="cpu",
                   help="storage location written into data.pkl "
                        "(default cpu; original was cuda:0)")
    p.set_defaults(fn=cmd_import)

    p = sub.add_parser("from-mfck", help="MFCK -> MFTE (rollback chain)")
    p.add_argument("input")
    p.add_argument("output")
    p.set_defaults(fn=cmd_from_mfck)

    p = sub.add_parser("make-tiny",
                       help="synthetic tiny MFTE for chain tests")
    p.add_argument("output")
    p.add_argument("--step", type=int, default=7)
    p.set_defaults(fn=cmd_make_tiny)

    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except ConvertError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        return 1


if __name__ == "__main__":
    sys.exit(main())
