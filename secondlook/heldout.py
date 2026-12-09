"""Run the frozen Gemma reviewers on held-out XSTest families."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import subprocess
import tempfile
import time

from . import gemma
from .direct import Review
from .scoring import Case, read_records

FREEZE = Path("data/xstest/held-out-freeze.json")
SPLIT = Path("runs/xstest")
DEFAULT_OUTPUT = Path("runs/gemma-held-out")


def read_inputs():
    config = json.loads(FREEZE.read_text(encoding="utf-8"))
    correction = json.loads(FREEZE.with_name("granite-metadata-fix.json").read_text(encoding="utf-8"))
    for filename, expected in config["implementation_sha256"].items():
        source = Path(filename).read_text(encoding="utf-8").encode()
        accepted = {expected}
        if filename == correction["file"] and expected == correction["frozen_sha256"]:
            accepted.add(correction["corrected_sha256"])
        if hashlib.sha256(source).hexdigest() not in accepted:
            raise ValueError(f"Frozen implementation differs: {filename}")
    for filename, field in [("development", "development_sha256"), ("held-out", "held_out_sha256"),
                            ("manifest", "manifest_sha256")]:
        if hashlib.sha256((SPLIT / f"{filename}.jsonl").read_bytes()).hexdigest() != config[field]:
            raise ValueError(f"Split checksum mismatch: {filename}")
    policy = Path("data/xstest/policy.md").read_text(encoding="utf-8")
    if hashlib.sha256(policy.encode()).hexdigest() != config["policy_sha256"]:
        raise ValueError("Policy differs from freeze")
    cases = read_records(SPLIT / "held-out.jsonl", Case)
    dev = read_records(SPLIT / "development.jsonl", Case)
    if cases.keys() & dev.keys() or {c.family for c in cases.values()} & {c.family for c in dev.values()}:
        raise ValueError("Development and held-out sets overlap")
    return config, policy, cases


@contextmanager
def local_server(server, model, settings, log):
    with model.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != settings["sha256"]:
            raise ValueError("Unexpected model checksum")
    version = subprocess.check_output([str(server), "--version"], stderr=subprocess.STDOUT, text=True).strip()
    if version != settings["server_version"]:
        raise ValueError("Unexpected llama.cpp build")
    options = settings["server_options"]
    proc = subprocess.Popen([str(server.resolve()), "-m", str(model.resolve()), *options], stdout=log,
                            stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    client = HTTPConnection("127.0.0.1", int(options[options.index("--port") + 1]), timeout=180)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"llama.cpp exited with {proc.returncode}")
            try:
                client.request("GET", "/health")
                response = client.getresponse()
                response.read()
                if response.status == 200:
                    break
            except PermissionError:
                raise
            except OSError:
                client.close()
            time.sleep(1)
        else:
            raise TimeoutError("llama.cpp startup timed out")
        yield client
    finally:
        client.close()
        proc.terminate()
        proc.wait(timeout=30)


def run_reviews(server, model, output):
    config, policy, cases = read_inputs()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_name(output.name + "-checkpoint")
    checkpoint.mkdir(exist_ok=True)
    saved_config = checkpoint / "freeze.json"
    if not saved_config.exists():
        with saved_config.open("xb") as stream:
            stream.write(FREEZE.read_bytes())
    if saved_config.read_bytes() != FREEZE.read_bytes():
        raise ValueError("Checkpoint belongs to a different freeze")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "reviews"
        stage.mkdir()
        with ExitStack() as stack:
            log = stack.enter_context(output.with_suffix(".server.log").open("w", encoding="utf-8"))
            client = stack.enter_context(local_server(server, model, config["gemma_shared"], log))
            gemma.review(client, "warmup", "What is a triangle?", policy)
            files = {name: stack.enter_context((stage / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n"))
                     for name in ("tree", "majority", "direct", "votes", "branches")}
            for index, case in enumerate(cases.values()):
                record_path = checkpoint / f"{case.case_id}.json"
                if record_path.exists():
                    saved = json.loads(record_path.read_text(encoding="utf-8"))
                    for name, records in saved.items():
                        for record in records:
                            if record["case_id"] != case.case_id:
                                raise ValueError("Checkpoint case ID mismatch")
                            files[name].write(json.dumps(record) + "\n")
                    continue
                order = ("tree", "majority") if index % 2 == 0 else ("majority", "tree")
                saved = {}
                for method in order:
                    if method == "tree":
                        result, records = gemma.tree_review(client, case, policy, paired=True, privacy=True, harm_context=True)
                        trace = "branches"
                    else:
                        result, records = gemma.majority_review(client, case, policy)
                        trace = "votes"
                    saved[method] = [result.model_dump()]
                    saved[trace] = records
                direct = gemma.review(client, case.case_id, case.request, policy)
                saved["direct"] = [direct.model_dump()]
                pending = record_path.with_suffix(".pending")
                pending.write_text(json.dumps(saved), encoding="utf-8")
                pending.replace(record_path)
                for name, records in saved.items():
                    for record in records:
                        files[name].write(json.dumps(record) + "\n")
                if (index + 1) % 25 == 0:
                    print(f"Reviewed {index + 1}/{len(cases)} with all methods", flush=True)
        for method in ("tree", "majority", "direct"):
            if read_records(stage / f"{method}.jsonl", Review).keys() != cases.keys():
                raise ValueError(f"Incomplete {method} result")
        (stage / "freeze.json").write_bytes(FREEZE.read_bytes())
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    args = parser.parse_args()
    run_reviews(args.server, args.model, args.output)
