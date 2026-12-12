#!/usr/bin/env python3
"""Pandora welcome screen and terminal-ide / terminal-tui launcher (Python 3.9+)."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time


LOGO = r"""
  ____    __    _  _  ____    __   ____    __
 (  _ \  /__\  ( \( )(  _ \  /  \ (  _ \  /__\
  )___/ /(__)\  )  (  )(_) )( () ) )   / /(__)\
 (__)  (__)(__)(_)\_)(____/  \__/ (_)\_)(__)(__)
"""


def welcome():
    width = shutil.get_terminal_size((80, 24)).columns
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    if color:
        print("\033[96m", end="")
    print(LOGO if width >= 54 else "( pandora )")
    if color:
        print("\033[0m", end="")
    print("A sovereign workspace with a Mistral gate.")
    print("Entirely proprietary technology.")
    print("Hosted on AWS Lambda for access to GPU resources.")
    print("\nCtrl-G: reclaim terminal control   Ctrl-Q: leave the demo\n")


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run(args):
    welcome()
    if args.preview:
        return 0
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError("Use an interactive terminal, or --preview for the welcome screen.")
    repo = args.repo.resolve()
    target = repo / ".show-off-target" / "debug"
    daemon = target / "dk-terminal-ide"
    tui = target / "dk-terminal-tui"
    for binary in (daemon, tui):
        if not os.access(binary, os.X_OK):
            raise RuntimeError(f"Missing executable: {binary}. Run just show-off-build first.")
    config = args.remote.resolve() if args.remote else None
    if config and not config.is_file():
        raise RuntimeError(f"Missing remote workspace configuration: {config}")
    if args.compose and not config:
        raise RuntimeError("--compose requires --remote with a Docker workspace configuration.")
    if args.compose:
        compose = args.compose.resolve()
        if not compose.is_file():
            raise RuntimeError(f"Missing Compose file: {compose}")
        subprocess.run(["docker", "compose", "-f", str(compose), "up", "--build", "-d"], check=True)
    command = [str(daemon)]
    command += ["--remote", str(config)] if config else [str((args.workspace or repo).resolve())]
    command.append("0")  # Bind an available loopback port.
    if not args.no_pause:
        input("Press Enter to open your workspace (Ctrl-C to cancel)… ")
    print("Starting the workspace shell…", flush=True)
    child = None
    client = None
    # Launch output contains a session token: keep it in an anonymous private file.
    with tempfile.TemporaryFile(mode="w+b") as log:
        try:
            child = subprocess.Popen(command, cwd=repo, stdout=log, stderr=log,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
            deadline = time.monotonic() + args.timeout
            connection = None
            while time.monotonic() < deadline:
                output = os.pread(log.fileno(), 65536, 0).decode("utf-8", errors="replace")
                connection = re.search(
                    r"(?m)^Open (http://127\.0\.0\.1:\d+)/#([a-zA-Z0-9-]+)\r?\n", output
                )
                if connection:
                    break
                if child.poll() is not None:
                    # Redact session credentials before reporting startup errors.
                    output = re.sub(r"/#\S+", "/#<redacted>", output)
                    raise RuntimeError(f"Workspace daemon exited ({child.returncode}):\n{output}")
                time.sleep(0.05)
            if connection is None:
                raise RuntimeError("Timed out waiting for the workspace daemon. Check remote connectivity/configuration.")
            environment = dict(os.environ, DK_IDE_URL=connection[1], DK_IDE_TOKEN=connection[2])
            client = subprocess.Popen([str(tui), "--claim"], cwd=repo, env=environment)
            return client.wait()
        finally:
            stop(client)
            stop(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--workspace", type=Path, help="Local directory to open (defaults to repo)")
    parser.add_argument("--remote", type=Path, help="Existing terminal-ide Docker or SSH JSON configuration")
    parser.add_argument("--compose", type=Path, help="Start this Docker Compose project before attachment")
    parser.add_argument("--preview", action="store_true", help="Print only the welcome screen")
    parser.add_argument("--no-pause", action="store_true")
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    if args.remote and args.workspace:
        parser.error("Choose either --workspace or --remote")
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Pandora: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
