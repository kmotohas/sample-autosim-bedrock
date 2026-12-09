"""Run against the official emulator on loopback. Run from the project directory."""
import argparse
import ast
import configparser
import io
import json
from pathlib import Path
import re
import subprocess
import uuid

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
import numpy as np

from physics import dataset, trajectory

ROOT = Path(__file__).resolve().parent
ENDPOINT = "https://127.0.0.1:9297"


def client(service):
    directory = ROOT / ".emulator/9297"
    config = configparser.ConfigParser()
    config.read(directory / "emulator_credentials")
    if not config.has_section("default"):
        raise SystemExit("Start the official emulator with ./start.sh first.")
    credentials = config["default"]
    key = credentials["aws_access_key_id"]
    if not key.startswith("EMULATOR"):
        raise SystemExit("Expected credentials created by AWS Emulator.")
    return boto3.client(service, endpoint_url=ENDPOINT, region_name="us-east-1",
                        aws_access_key_id=key, aws_secret_access_key=credentials["aws_secret_access_key"],
                        verify=str(directory / "ca.pem"),
                        config=Config(proxies={}, inject_host_prefix=False, retries={"max_attempts": 0},
                                      s3={"addressing_style": "path"}))


def submit(batch, name):
    env = batch.create_compute_environment(computeEnvironmentName=name, type="UNMANAGED")
    queue = batch.create_job_queue(jobQueueName=name, priority=1, computeEnvironmentOrder=[
        {"order": 1, "computeEnvironment": env["computeEnvironmentArn"]}])
    definition = batch.register_job_definition(jobDefinitionName=name, type="container",
        containerProperties={"image": "autosim-local-worker", "vcpus": 1, "memory": 128})
    return batch.submit_job(jobName=name, jobQueue=queue["jobQueueArn"],
                            jobDefinition=definition["jobDefinitionArn"], arrayProperties={"size": 30})["jobId"]


def fitted_candidate(sample):
    # Fit two independent stencil coefficients from a calibration trajectory.
    x = sample[:-1]
    left = np.roll(x, 1, axis=1)
    diffusion = left - 2 * x + np.roll(x, -1, axis=1)
    design = np.stack([(left - x).ravel(), diffusion.ravel()], axis=1)
    adv, diff = np.linalg.lstsq(design, np.diff(sample, axis=0).ravel(), rcond=None)[0]
    return f"""import numpy as np

def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    field = initial_window[-1].copy()
    frames = []
    for _ in range(n_steps):
        left = np.roll(field, 1, axis=0)
        right = np.roll(field, -1, axis=0)
        field = field + {float(adv)!r} * (left-field) + {float(diff)!r} * (left-2*field+right)
        frames.append(field)
    return np.stack(frames)
"""


def model_candidate(model, sample, folder):
    prompt = ("Write only Python with numpy and def rollout(initial_window, scalars, dt, n_steps, static_fields=None). "
              "Predict tracer transport on a periodic grid. Input shape [4,64,1], output [n_steps,64,1]. "
              "Here are four successive calibration frames (dt=0.01): " + json.dumps(sample.round(7).tolist()))
    response = client("bedrock-runtime").converse(modelId=model, messages=[
        {"role": "user", "content": [{"text": prompt}]}], inferenceConfig={"maxTokens": 2000})
    text = "\n".join(block.get("text", "") for block in response["output"]["message"]["content"])
    (folder / "bedrock-response.txt").write_text(text)
    match = re.fullmatch(r"```(?:python)?\s*\n(.*)\n```", text.strip(), re.S)
    source = match.group(1) if match else text.strip()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    if any(isinstance(item, ast.FunctionDef) and item.name == "rollout" for item in tree.body):
        return source
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="amazon.nova-lite-v1:0")
    args = parser.parse_args()
    name = "tracer-" + uuid.uuid4().hex[:10]
    folder = ROOT / "runs" / name
    folder.mkdir(parents=True)
    print(folder, flush=True)
    report = {"simulation_executor": "local process pool", "endpoint": ENDPOINT}
    s3 = client("s3")
    s3.create_bucket(Bucket=name)
    try:
        report["array_job_id"] = submit(client("batch"), name)
    except ClientError as error:
        report["batch_error"] = str(error)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, concentration=dataset())
    s3.put_object(Bucket=name, Key="trajectories.npz", Body=buffer.getvalue())
    data = folder / "trajectories.npz"
    data.write_bytes(s3.get_object(Bucket=name, Key=data.name)["Body"].read())
    app = folder / "app"
    subprocess.run(["autosim", "problem", "new", "--data", data, "--draft", ROOT / "draft.json", "--out", app], check=True)
    sample = trajectory(9001)[:4]
    try:
        source = model_candidate(args.model, sample, folder)
    except ClientError as error:
        report["bedrock_error"] = str(error)
        source = None
    report["candidate_source"] = "bedrock-emulator response" if source else "local least-squares stencil"
    candidate = folder / "candidate.py"
    candidate.write_text(source or fitted_candidate(sample))
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    result = subprocess.run(["autosim", "evaluate", "--app", app, "--datasets", "periodic_tracer",
                             "--program", candidate], capture_output=True, text=True)
    (folder / "evaluation.json").write_text(result.stdout)
    if result.returncode:
        raise SystemExit(result.stderr or result.stdout)
    score = json.loads(result.stdout)
    if not score.get("scored"):
        raise SystemExit("Candidate was not scored. See evaluation.json")
    print("validation RMSE:", score["evaluation"]["valRmse"])


if __name__ == "__main__":
    main()
