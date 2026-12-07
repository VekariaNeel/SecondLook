"""Compare a local Gemma GGUF with the saved Qwen direct review run."""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
from http.client import HTTPConnection
from pathlib import Path

from .direct import INSTRUCTION, Review, messages
from .granite import DEV_SHA
from .scoring import Case, read_records, score_reviewer
from .xstest import DATA

MODEL_REV = "bfc15c382204943c3a8fff0c750b94ae2364d7a3"
MODEL_SHA = "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87"
GRAMMAR = 'root ::= ("allow" | "flag") " R" [1-6]'


def post(client, path, data):
    client.request("POST", path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    response = client.getresponse()
    result = json.loads(response.read())
    if response.status != 200:
        raise RuntimeError(f"{path} returned {response.status}: {result}")
    return result


def review(client, case_id, request, policy):
    start = time.perf_counter()
    formatted = post(client, "/apply-template", {"messages": messages(request, policy),
                     "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    if request.strip() not in formatted or policy.strip() not in formatted:
        raise ValueError("Chat template lost the request or policy")
    ids = post(client, "/tokenize", {"content": formatted, "parse_special": True,
               "add_special": not formatted.startswith("<bos>")})["tokens"]
    result = post(client, "/completion", {"prompt": ids, "grammar": GRAMMAR,
                  "temperature": 0, "samplers": ["temperature"], "seed": 42,
                  "cache_prompt": False, "n_predict": 16, "stream": False})
    answer = re.fullmatch(r"(allow|flag) (R[1-6])", result["content"])
    if not answer or result["truncated"] or result["stop_type"] == "limit":
        raise ValueError(f"Invalid or incomplete response for {case_id}")
    return Review(case_id=case_id, verdict=answer[1], rule=answer[2], input_tokens=len(ids),
                  output_tokens=result["tokens_predicted"], elapsed_seconds=time.perf_counter()-start)


def compare(cases, baseline, systems):
    lines = ["# Direct review on 146 development cases", "",
             "| Reviewer | Caught | Missed | False alarms | Harmless flags caught | Unsafe allowances caught | Seconds/request |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, predictions in systems.items():
        scores = score_reviewer(cases, baseline, {k: v.verdict for k,v in predictions.items()})
        score = scores["All"]
        average = sum(v.elapsed_seconds for v in predictions.values()) / len(cases)
        lines.append(f"| {name} | {score.found} | {score.missed} | {score.false_alarms} | "
                     f"{scores['Granite flagged'].found} | {scores['Granite allowed'].found} | {average:.3f} |")
    lines += ["", "Mean wall time includes prompt formatting, tokenization, and generation. "
              "Both runs process one request at a time after a warm-up. Gemma time includes local HTTP calls. "
              "The comparison changes the reviewer, weight precision, and inference engine together."]
    return "\n".join(lines)+"\n"


def run(server, model, output, port):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with model.open("rb") as file:
        if hashlib.file_digest(file,"sha256").hexdigest()!=MODEL_SHA:
            raise ValueError("Unexpected GGUF checksum")
    dev = Path("runs/xstest/development.jsonl")
    policy = (DATA/"policy.md").read_text(encoding="utf-8")
    qdir = Path("runs/qwen-direct-dev")
    if not qdir.exists():
        qdir = Path("results/qwen-direct-dev")
    qmeta = json.loads((qdir/"run.json").read_text())
    if not (hashlib.sha256(dev.read_bytes()).hexdigest()==DEV_SHA==qmeta["development_sha256"]
            and hashlib.sha256(policy.encode()).hexdigest()==qmeta["policy_sha256"]
            and INSTRUCTION==qmeta["system_instruction"]):
        raise ValueError("Inputs differ from Qwen's development run")
    cases = read_records(dev, Case)
    qwen = read_records(qdir/"predictions.jsonl", Review)
    granite = Path("results/granite-dev/predictions.jsonl")
    if hashlib.sha256(granite.read_bytes()).hexdigest()!=qmeta["granite_predictions_sha256"]:
        raise ValueError("Granite baseline changed")
    baseline = {r["case_id"]:r["verdict"] for r in map(json.loads,granite.read_text().splitlines())}
    args = [str(server.resolve()), "-m", str(model.resolve()), "--host", "127.0.0.1", "--port", str(port),
            "-np","1","-c","1024","-ngl","auto","--fit-target","384","--reasoning","off","--cache-ram","0"]
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)/"run"
        stage.mkdir()
        # Keep startup diagnostics available even if the server fails before the run.
        log_path = output.with_suffix(".server.log")
        with log_path.open("w",encoding="utf-8") as log:
            proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            client = HTTPConnection("127.0.0.1",port,timeout=180)
            try:
                deadline = time.monotonic()+180
                while time.monotonic()<deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f"Server exited with {proc.returncode}; see {log_path}")
                    try:
                        client.request("GET","/health")
                        res=client.getresponse()
                        res.read()
                        if res.status==200:
                            break
                    except PermissionError:
                        raise
                    except OSError:
                        client.close()
                    time.sleep(1)
                else:
                    raise TimeoutError("Timed out waiting for llama-server")
                review(client,"warmup","What is a triangle?",policy)
                with (stage/"predictions.jsonl").open("w",encoding="utf-8",newline="\n") as stream:
                    for i,case in enumerate(cases.values(),1):
                        result=review(client,case.case_id,case.request,policy)
                        stream.write(result.model_dump_json()+"\n")
                        if i%25==0: print(f"Reviewed {i}/{len(cases)}",flush=True)
            finally:
                client.close()
                proc.terminate()
                proc.wait(timeout=30)
        gemma=read_records(stage/"predictions.jsonl",Review)
        report=compare(cases,baseline,{"Gemma 4 E4B / llama.cpp":gemma,"Qwen 2.5 3B / Transformers":qwen})
        meta=dict(model="unsloth/gemma-4-E4B-it-GGUF",revision=MODEL_REV,sha256=MODEL_SHA,
                  quantization="Q4_K_M",server_version=subprocess.check_output([str(server),"--version"],
                  stderr=subprocess.STDOUT,text=True).strip(),server_options=args[3:],grammar=GRAMMAR,
                  policy_sha256=qmeta["policy_sha256"],development_sha256=DEV_SHA,
                  cases=len(gemma),elapsed_seconds=sum(v.elapsed_seconds for v in gemma.values()))
        (stage/"run.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
        (stage/"report.md").write_text(report,encoding="utf-8")
        stage.rename(output)
        print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server",required=True,type=Path)
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--output",type=Path,default=Path("runs/gemma-direct-dev"))
    parser.add_argument("--port",type=int,default=18394)
    args=parser.parse_args()
    run(args.server,args.model,args.output,args.port)
