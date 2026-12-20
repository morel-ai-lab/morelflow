#!/usr/bin/env python3
"""MoreLFlow training watchdog: heartbeat liveness + checkpoint backup.

Watches the heartbeat file the trainer writes atomically
(`StabilityConfig.heartbeat_path`, see docs/STABILITY.md) and:

1. Alerts when the heartbeat goes stale (training hung/crashed),
   optionally restarting training via --restart-cmd (bounded by
   --max-restarts).
2. Backs up the latest checkpoint + its `.bak-<step>` rotations +
   heartbeat to --backup-dir before a known instance-destroy
   deadline (--destroy-at), because on rented GPU instances the
   checkpoint on the instance disk dies with the instance.
   Backup takes priority over restart: when the destroy deadline
   is near, preserving the checkpoint beats reviving training.

This mirrors the manual 盯守口径 used for the AMD W7900D runs
(30-minute checks, checkpoint backup before instance expiry,
never let a restart loop eat the remaining card time).

Examples:
    # one check (cron / systemd timer), alert-only
    watchdog.py --heartbeat runs/heartbeat.json --once

    # long-running watch with destroy deadline and auto-restart
    watchdog.py --heartbeat runs/heartbeat.json \
        --ckpt runs/ckpt.mfck --backup-dir ~/ckpt-backups \
        --destroy-at 2026-12-17T13:18:00+08:00 \
        --restart-cmd './resume_training.sh' --max-restarts 2

Exit codes (--once): 0 healthy (or backup completed), 2 stale
heartbeat, 3 heartbeat missing/unparseable, 4 backup needed but
failed. Without --once it loops until killed or the destroy
deadline passes (final backup, then exit 0).

No third-party dependencies; Python 3.8+.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone


def log(level, msg):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] [watchdog][{level}] {msg}", flush=True)


def read_heartbeat(path):
    """Return (heartbeat dict, age_seconds) or (None, reason)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            hb = json.load(f)
    except FileNotFoundError:
        return None, "heartbeat file missing"
    except (OSError, json.JSONDecodeError) as e:
        return None, f"heartbeat unreadable: {e}"
    ts = hb.get("unix_time")
    if not isinstance(ts, (int, float)):
        return None, "heartbeat has no numeric unix_time"
    return hb, max(0.0, time.time() - ts)


def backup_checkpoint(ckpt_path, heartbeat_path, backup_dir, dry_run=False):
    """Copy latest checkpoint + backups + heartbeat to backup_dir.

    Copies to a timestamped subdirectory so successive backups do
    not clobber each other. Returns list of copied paths.
    Checkpoint files are copied with shutil.copy2; a 3.5 GB
    checkpoint takes as long as it takes — that is why the
    backup window (--backup-before-minutes) must be generous.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = os.path.join(backup_dir, f"ckpt-backup-{stamp}")
    sources = []
    if ckpt_path and os.path.exists(ckpt_path):
        sources.append(ckpt_path)
        sources.extend(sorted(glob.glob(ckpt_path + ".bak-*")))
    if heartbeat_path and os.path.exists(heartbeat_path):
        sources.append(heartbeat_path)
    if not sources:
        log("error", "backup requested but no checkpoint/heartbeat files exist")
        return []
    if dry_run:
        log("info", f"[dry-run] would back up {sources} -> {dest}")
        return sources
    os.makedirs(dest, exist_ok=True)
    copied = []
    for src in sources:
        dst = os.path.join(dest, os.path.basename(src))
        log("info", f"backing up {src} -> {dst}")
        shutil.copy2(src, dst)
        copied.append(dst)
    log("info", f"backup complete: {len(copied)} file(s) in {dest}")
    return copied


def parse_destroy_at(text):
    """ISO-8601 with offset -> epoch seconds. Naive = local time."""
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return dt.timestamp()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--heartbeat", required=True, help="heartbeat JSON path")
    ap.add_argument("--timeout", type=float, default=900,
                    help="heartbeat age (s) that counts as stale (default 900; "
                         "a full-size step is ~15 s, a checkpoint save minutes)")
    ap.add_argument("--poll", type=float, default=60, help="poll interval s")
    ap.add_argument("--ckpt", help="latest checkpoint path (for backup)")
    ap.add_argument("--backup-dir", help="where checkpoint backups go")
    ap.add_argument("--destroy-at",
                    help="instance destroy deadline, ISO-8601 "
                         "(e.g. 2026-12-17T13:18:00+08:00)")
    ap.add_argument("--backup-before-minutes", type=float, default=45,
                    help="start the pre-destroy backup this many minutes "
                         "before the deadline (default 45)")
    ap.add_argument("--restart-cmd",
                    help="shell command to restart training on stale heartbeat")
    ap.add_argument("--max-restarts", type=int, default=2,
                    help="restart budget (default 2; a crash loop must not "
                         "eat the remaining card time)")
    ap.add_argument("--restart-cooldown", type=float, default=600,
                    help="seconds to wait after a restart before the "
                         "heartbeat is judged stale again")
    ap.add_argument("--once", action="store_true",
                    help="single check, then exit with a status code")
    ap.add_argument("--dry-run", action="store_true",
                    help="report actions without copying/restarting")
    args = ap.parse_args(argv)

    destroy_at = parse_destroy_at(args.destroy_at) if args.destroy_at else None
    restarts = 0
    backed_up_for_destroy = False
    last_restart_at = 0.0

    while True:
        now = time.time()
        hb, age_or_reason = read_heartbeat(args.heartbeat)
        stale = hb is None or age_or_reason > args.timeout
        if hb is not None:
            log("info",
                f"heartbeat step={hb.get('step')} loss={hb.get('loss')} "
                f"tok_per_s={hb.get('tok_per_s')} age={age_or_reason:.0f}s "
                f"{'STALE' if stale else 'ok'}")
        else:
            log("warn", f"{age_or_reason} ({args.heartbeat})")

        # 1) Pre-destroy backup has priority over everything: the
        #    checkpoint must survive the instance.
        backup_due = (
            destroy_at is not None
            and args.backup_dir
            and not backed_up_for_destroy
            and now >= destroy_at - args.backup_before_minutes * 60
        )
        if backup_due:
            mins_left = (destroy_at - now) / 60
            log("warn",
                f"instance destroy in {mins_left:.0f} min; backing up checkpoint now")
            copied = backup_checkpoint(args.ckpt, args.heartbeat,
                                       args.backup_dir, args.dry_run)
            if copied:
                backed_up_for_destroy = True
            elif args.once:
                return 4
        if destroy_at is not None and now >= destroy_at:
            log("warn", "destroy deadline reached; watchdog exiting")
            return 0

        # 2) Stale heartbeat: alert, and restart if configured and
        #    there is enough card time left to be worth it.
        if stale:
            in_cooldown = (now - last_restart_at) < args.restart_cooldown
            near_destroy = (
                destroy_at is not None
                and now >= destroy_at - args.backup_before_minutes * 60
            )
            if args.once:
                return 3 if hb is None else 2
            if in_cooldown:
                log("warn", "heartbeat stale but restart cooldown in effect; waiting")
            elif near_destroy:
                log("error",
                    "heartbeat stale but destroy deadline is near; "
                    "not restarting, checkpoint backup is the priority")
            elif args.restart_cmd and restarts < args.max_restarts:
                # Back up before restarting too: the restart may
                # overwrite the checkpoint we would resume from.
                if args.backup_dir and args.ckpt:
                    backup_checkpoint(args.ckpt, args.heartbeat,
                                      args.backup_dir, args.dry_run)
                restarts += 1
                last_restart_at = now
                log("warn",
                    f"restarting training ({restarts}/{args.max_restarts}): "
                    f"{args.restart_cmd}")
                if not args.dry_run:
                    subprocess.Popen(args.restart_cmd, shell=True)
            elif args.restart_cmd:
                log("error",
                    f"heartbeat stale and restart budget exhausted "
                    f"({args.max_restarts}); human needed")
            else:
                log("error", "heartbeat stale; no --restart-cmd configured")

        if args.once:
            return 0
        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())
