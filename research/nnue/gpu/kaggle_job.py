#!/usr/bin/env python3
"""Writes the folder of a private Kaggle GPU job, for `kaggle kernels push -p FOLDER`.

    kaggle_job.py FOLDER --user USER --name nnue-test --dataset USER/SLUG [--dataset ...] \\
        [--resume USER/JOB] -- COMMAND [&& COMMAND ...]

A Kaggle script is one file, so the trainer's files travel inside it and are unpacked next to it. The
job then runs COMMAND in bash with these set:

    $IN    a folder with a link to every file of the datasets
    $OUT   /kaggle/working, what Kaggle keeps of the job (checkpoints, weights, logs)

`--resume` attaches an earlier job's output; its checkpoints and weights are copied to $OUT first.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("train.py", "shards.py")

SCRIPT = '''\
import os, shutil, subprocess, sys
from pathlib import Path

FILES = {files!r}
COMMAND = {command!r}
RESUME = {resume!r}

code, data, out = Path("/tmp/code"), Path("/tmp/in"), Path("/kaggle/working")
code.mkdir(exist_ok=True)
data.mkdir(exist_ok=True)
for name, text in FILES.items():
    (code / name).write_text(text)
for f in Path("/kaggle/input").rglob("*"):
    if f.is_file():
        if RESUME and f.suffix in (".ckpt", ".f32") and RESUME in f.parts:
            shutil.copy(f, out / f.name)
        elif not (data / f.name).exists():
            (data / f.name).symlink_to(f)
subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; nproc; free -g | head -2; df -h /tmp /kaggle/working; ls -L -l /tmp/in | wc -l", shell=True)
if subprocess.run([sys.executable, "-c", "import zstandard"], capture_output=True).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "zstandard"], check=True)
sys.stdout.flush()
done = subprocess.run(["bash", "-c", COMMAND], cwd=code, env=os.environ | {{"IN": str(data), "OUT": str(out)}})
print("exit code", done.returncode)
# 3 is a clean stop at a checkpoint (train.py).
sys.exit(0 if done.returncode == 3 else done.returncode)
'''


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--user", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--dataset", action="append", default=[])
    p.add_argument("--resume")
    p.add_argument("command", nargs="+")
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    script = SCRIPT.format(
        files={f: (HERE / f).read_text() for f in FILES},
        command=" ".join(a.command),
        resume=a.resume and a.resume.split("/")[-1],
    )
    (a.folder / "job.py").write_text(script)
    meta = {
        "id": f"{a.user}/{a.name}",
        "title": a.name,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": a.dataset,
        "kernel_sources": [a.resume] if a.resume else [],
        "competition_sources": [],
        "model_sources": [],
    }
    (a.folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
