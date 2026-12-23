"""AWS Batch job: build an AutoSim problem from the CFD sweep and search a surrogate.

Steps
1. Download every scenario of the run from S3 (runs/<RUN_ID>/scenarios/).
2. Assemble them into one AutoSim dataset (trajectories.npz + draft.json).
3. `autosim problem new` scaffolds the application directory and the split.
4. `autosim run` lets Claude Code (Amazon Bedrock) write and revise simulator programs.
5. Upload the dataset, the application and the run bundle to runs/<RUN_ID>/.

Environment: DATA_BUCKET, RUN_ID, BEDROCK_MODEL_ID, AWS_REGION,
             AUTOSIM_ITERATIONS (default 4), AGENT_EFFORT (default high).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import boto3

RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
MODEL_ID = re.compile(r"^[a-z0-9.:-]{3,120}$")
EFFORTS = {"low", "medium", "high", "xhigh"}
DATASET = "vehicle_wake"
WORK = Path("/work")
HOME = Path(os.environ.get("HOME", "/home/autosim"))

s3 = boto3.client("s3")


def log(message):
    print(f"[runner] {message}", flush=True)


def settings():
    run_id = os.environ["RUN_ID"]
    model = os.environ["BEDROCK_MODEL_ID"]
    effort = os.environ.get("AGENT_EFFORT", "high")
    iterations = int(os.environ.get("AUTOSIM_ITERATIONS", "4"))
    if not RUN_ID.fullmatch(run_id):
        sys.exit(f"invalid RUN_ID {run_id!r}")
    if not MODEL_ID.fullmatch(model):
        sys.exit(f"invalid BEDROCK_MODEL_ID {model!r}")
    if effort not in EFFORTS:
        sys.exit(f"invalid AGENT_EFFORT {effort!r}")
    if not 0 <= iterations <= 50:
        sys.exit("AUTOSIM_ITERATIONS must be 0..50")
    return run_id, model, effort, iterations


def download_scenarios(bucket, prefix, target):
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            name = item["Key"].rsplit("/", 1)[-1]
            if re.fullmatch(r"scenario_\d{4}\.(npz|json)", name):
                s3.download_file(bucket, item["Key"], str(target / name))
                count += name.endswith(".npz")
    if count < 5:
        sys.exit(f"only {count} scenarios under s3://{bucket}/{prefix}; need at least 5 for a 3-way split")
    log(f"downloaded {count} scenarios")
    return count


def upload_tree(bucket, root, prefix):
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            s3.upload_file(str(path), bucket, prefix + path.relative_to(root).as_posix())


def configure_claude(model):
    """Claude Code reads env from settings.json; AutoSim forwards only a fixed env list."""
    path = HOME / ".claude/settings.json"
    config = json.loads(path.read_text())
    config["env"].update({
        "AWS_REGION": os.environ["AWS_REGION"],
        # Pin every Claude Code model slot to the one inference profile the IAM role allows.
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
        "ANTHROPIC_SMALL_FAST_MODEL": model,
    })
    path.write_text(json.dumps(config, indent=2))


def status_uploader(bucket, run_dir, key, stop):
    """Mirror status.json to S3 every 60 s so the operator can follow the search."""
    while not stop.wait(60):
        status = run_dir / "status.json"
        if status.exists():
            try:
                s3.upload_file(str(status), bucket, key)
            except Exception as error:  # keep the search running on a transient S3 error
                log(f"status upload failed: {error}")


def main():
    run_id, model, effort, iterations = settings()
    bucket = os.environ["DATA_BUCKET"]
    base = f"runs/{run_id}/"
    cases, dataset, project = WORK / "cases", WORK / "dataset", WORK / "project"
    app, run_dir = project / "autosim", WORK / "runs" / DATASET

    download_scenarios(bucket, base + "scenarios/", cases)
    dataset.mkdir(parents=True)
    subprocess.run([sys.executable, "-m", "cfd.assemble", "--in-dir", str(cases),
                    "--out-npz", str(dataset / "trajectories.npz"), "--out-draft", str(dataset / "draft.json")],
                   check=True, cwd="/opt/sim")
    upload_tree(bucket, dataset, base + "dataset/")

    # The application lives in its own Git repository, which AutoSim hides from the agent when bwrap works.
    project.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    subprocess.run(["autosim", "problem", "new", "--data", str(dataset / "trajectories.npz"),
                    "--draft", str(dataset / "draft.json"), "--out", str(app)], check=True)
    (app / "agent.yaml").write_text(
        "agent:\n  harness: claude\n"
        f"  model: {model}\n  effort: {effort}\n"
        # Fargate task-role credentials reach Claude Code only through this variable.
        "secret_env: [AWS_CONTAINER_CREDENTIALS_RELATIVE_URI]\n")
    # Only the application's own copy (hidden from the agent when bwrap works) may remain on disk.
    shutil.rmtree(cases)
    shutil.rmtree(dataset)
    configure_claude(model)
    doctor = subprocess.run(["autosim", "doctor", "--json"], capture_output=True, text=True)
    print(doctor.stdout, doctor.stderr, flush=True)
    sandbox = subprocess.run(["bwrap", "--ro-bind", "/", "/", "--unshare-net", "true"],
                             capture_output=True, text=True)
    isolation = "bwrap" if sandbox.returncode == 0 else "container-only"
    log(f"agent isolation: {isolation} {sandbox.stderr.strip()}")

    run_dir.parent.mkdir(parents=True)
    stop = threading.Event()
    watcher = threading.Thread(target=status_uploader, daemon=True,
                               args=(bucket, run_dir, base + "autosim/status.json", stop))
    watcher.start()
    started = time.time()
    command = ["autosim", "run", "--app", str(app), "--datasets", DATASET,
               "--iterations", str(iterations), "--kb", str(run_dir / "kb.sqlite")]
    log("running " + " ".join(command))
    code = subprocess.run(command, cwd=project).returncode
    stop.set()
    elapsed = time.time() - started

    best = subprocess.run(["autosim", "simulation", "best", "--dataset", DATASET, "--kb", str(run_dir)],
                          capture_output=True, text=True)
    (run_dir / "best.txt").write_text(best.stdout + best.stderr)
    manifest = {"runId": run_id, "model": model, "effort": effort, "iterations": iterations,
                "autosimExitCode": code, "searchSeconds": round(elapsed, 1), "agentIsolation": isolation}
    (run_dir / "job-manifest.json").write_text(json.dumps(manifest, indent=2))
    upload_tree(bucket, run_dir, base + "autosim/run/")
    upload_tree(bucket, app, base + "autosim/app/")
    log(json.dumps(manifest))
    log(f"results: s3://{bucket}/{base}autosim/")
    sys.exit(code)


if __name__ == "__main__":
    if os.environ.get("JOB") == "predict":
        from predict_job import main as run_predict
        sys.exit(run_predict())
    if "AGENT" in os.environ:
        from runner_v2 import main as run_v2
        sys.exit(run_v2())
    main()
