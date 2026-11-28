"""Execute a reviewed local MPT-Calculator checkout, explicitly opted in.

No solver download, hardware access, or automatic validation flags.
Use a dedicated disposable solver checkout/environment; upstream writes Results.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

UPSTREAM_COMMIT="ddb99c2abee02b832ede30f8703c4e3a157c5424"


def plan_case(config):
    geometry=config["geometry"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.(geo|py)",geometry):
        raise ValueError("geometry must be a simple reviewed .geo or OCC .py filename")
    f=config["frequencies_hz"]
    if not isinstance(f,list) or len(f)<2 or any(type(v) is not int or v<=0 for v in f) or len(set(f))!=len(f):
        raise ValueError("at least two distinct positive integer frequencies required")
    alpha=float(config["alpha_m"])
    if not np.isfinite(alpha) or alpha<=0:
        raise ValueError("invalid scale")
    order=config.get("order",2)
    mesh=config.get("mesh_size",3)
    if type(order) is not int or not 1<=order<=5 or type(mesh) is not int or not 1<=mesh<=5:
        raise ValueError("invalid order/mesh setting")
    pods=config.get("pod_points",13)
    if type(pods) is not int or not 2<=pods<=100:
        raise ValueError("invalid POD snapshot count")
    use_pod=config.get("use_pod",False)
    if type(use_pod) is not bool:
        raise ValueError("use_pod must be Boolean")
    omega=(2*np.pi*np.asarray(sorted(f))).tolist()
    return {"geometry":geometry,"alpha":alpha,"order":order,"h":mesh,
            "frequency_array":omega,"start_stop":[float(np.log10(omega[0])),
                float(np.log10(omega[-1])),len(omega)],"use_OCC":geometry.endswith(".py"),
            "use_POD":use_pod,"use_parallel":False,"cpus":1,"N_POD_points":pods}


def _git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True,timeout=15).strip()


def run_case(config, solver_root, output_dir, *, acknowledge=False):
    if acknowledge is not True:
        raise PermissionError("explicit trusted-code acknowledgement required")
    root=Path(solver_root).resolve()
    output=Path(output_dir).resolve()
    if output.is_relative_to(root):
        raise ValueError("output must be outside solver checkout")
    if _git(root,"rev-parse","HEAD")!=UPSTREAM_COMMIT:
        raise ValueError("unexpected upstream revision")
    if _git(root,"status","--porcelain","--untracked-files=all"):
        raise ValueError("solver checkout must initially be clean; use a dedicated checkout")
    kwargs=plan_case(config)
    custom=config.get("custom_geo")
    if custom:
        path=Path(custom)
        if path.suffix!=".geo" or path.name!=kwargs["geometry"]:
            raise ValueError("custom geometry must match planned .geo filename")
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=config.get("custom_geo_sha256"):
            raise ValueError("custom geometry hash mismatch")
        if (root/"GeoFiles"/path.name).exists():
            raise FileExistsError("refusing to overwrite existing geometry")
    timeout=config.get("timeout_s",900)
    if type(timeout) is not int or not 1<=timeout<=3600:
        raise ValueError("invalid timeout")
    output.mkdir(parents=True,exist_ok=False)
    # Write a real host script because the upstream main copies its caller.
    script=output/"solver_host.py"
    script.write_text(
        "import sys, json, pathlib\nimport numpy as np\n"
        "if __name__ == '__main__':\n"
        "    sys.path.insert(0, sys.argv[1])\n"
        "    from main import main\n"
        "    p=pathlib.Path(sys.argv[2])\n"
        "    kwargs=json.loads((p/'solver-plan.json').read_text())\n"
        "    result=main(**kwargs)\n"
        "    omega=np.asarray(result['FrequencyArray'],float)\n"
        "    tensors=np.asarray(result['TensorArray'],complex)\n"
        "    if tensors.shape!=(len(omega),9) or not np.isfinite(tensors).all():\n"
        "        raise RuntimeError('invalid solver output')\n"
        "    np.savetxt(p/'Frequencies.csv',omega,delimiter=',')\n"
        "    np.savetxt(p/'Tensors.csv',tensors,delimiter=',')\n"
        "    (p/'solver-summary.json').write_text(json.dumps({'sweep_name':str(result['SweepName']),"
        "'elements':int(result['NElements']),'ndof':str(result['NDOF'])}))\n",
        encoding="utf8")
    (output/"solver-plan.json").write_text(json.dumps(kwargs,indent=2))
    env=dict(os.environ,MPLBACKEND="Agg")
    installed=None
    try:
        if custom:
            installed=root/"GeoFiles"/Path(custom).name
            with installed.open("xb") as f:
                f.write(raw)
            (output/"input.geo").write_bytes(raw)
        with (output/"solver.log").open("w") as log:
            subprocess.run([sys.executable,str(script),str(root),str(output)],cwd=root,
                           env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout,check=True)
        mesh=root/"VolFiles"/(Path(kwargs["geometry"]).stem+".vol")
        if mesh.is_file():
            (output/"mesh.sha256").write_text(hashlib.sha256(mesh.read_bytes()).hexdigest()+"\n")
    finally:
        if installed is not None:
            installed.unlink(missing_ok=True)
    omega=np.loadtxt(output/"Frequencies.csv",delimiter=",",ndmin=1)
    if not np.allclose(omega,kwargs["frequency_array"],rtol=1e-9,atol=0):
        raise ValueError("solver output frequency mismatch")
    hashes={name:hashlib.sha256((output/name).read_bytes()).hexdigest()
            for name in ("Frequencies.csv","Tensors.csv","solver-plan.json","solver.log","solver-summary.json")}
    if custom:
        hashes["input.geo"]=hashlib.sha256((output/"input.geo").read_bytes()).hexdigest()
    if (output/"mesh.sha256").is_file():
        hashes["mesh.sha256"]=hashlib.sha256((output/"mesh.sha256").read_bytes()).hexdigest()
    result={"solver_commit":UPSTREAM_COMMIT,"source_hashes":hashes,
            "mesh_converged":False,"model_domain_valid":False,
            "status":"SOLVER_OUTPUT_UNVALIDATED"}
    (output/"provenance.json").write_text(json.dumps(result,indent=2))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--solver-root")
    p.add_argument("--output")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--acknowledge-trusted-code",action="store_true")
    a=p.parse_args()
    config_path=Path(a.config).resolve()
    c=json.loads(config_path.read_text())
    if c.get("custom_geo"):
        c["custom_geo"]=str(config_path.parent/c["custom_geo"])
    if not a.execute:
        print(json.dumps(plan_case(c),indent=2));return
    if not a.solver_root or not a.output:
        p.error("execution requires --solver-root and --output")
    print(run_case(c,a.solver_root,a.output,acknowledge=a.acknowledge_trusted_code))


if __name__=="__main__":
    main()
