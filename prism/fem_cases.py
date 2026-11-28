"""Generate explicit solid/closed-shell FEM cases for the pinned MPT-Calculator.

Geometry and material parameters are research assumptions, not measured alloys.
No solver execution or convergence certification occurs here.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MATERIALS={"aluminium":35e6,"brass":15e6,"copper":58e6}


def geometry_text(conductivity, thickness_fraction, maxh):
    if not np.isfinite(conductivity) or conductivity<=0 or not 0<maxh<=.3:
        raise ValueError("invalid conductivity or mesh size")
    if thickness_fraction is not None and not 0<thickness_fraction<1:
        raise ValueError("wall fraction must be between zero and one")
    lines=["algebraic3d","","solid outer = sphere (0, 0, 0; 100);",
           f"solid surface = sphere (0, 0, 0; 1) -maxh={maxh:.10g};",
           "solid rest = outer and not surface;"]
    if thickness_fraction is None:
        lines.extend(["tlo rest -transparent -col=[0,0,1];#air ",
                      f"tlo surface -col=[1,0,0];#metal -mur=1 -sig={conductivity:.12g}"])
    else:
        lines.extend([f"solid cavity = sphere (0, 0, 0; {1-thickness_fraction:.10g}) -maxh={maxh:.10g};",
                      "solid shell = surface and not cavity;",
                      "tlo rest -transparent -col=[0,0,1];#air ",
                      "tlo cavity -transparent -col=[0,0,1];#air ",
                      f"tlo shell -col=[1,0,0];#metal -mur=1 -sig={conductivity:.12g}"])
    return "\n".join(lines)+"\n"


def generate(root, *, radius_m=.005, frequencies_hz=(100000,200000,500000,1000000)):
    root=Path(root)
    if not np.isfinite(radius_m) or radius_m<=0 or len(frequencies_hz)<2 or any(
        type(f) is not int or f<=0 for f in frequencies_hz
    ) or len(set(frequencies_hz))!=len(frequencies_hz):
        raise ValueError("invalid case plan")
    root.mkdir(parents=True,exist_ok=False)
    cases=[]
    for material,nominal in MATERIALS.items():
        for scale in (.8,1.,1.2):
            sigma=nominal*scale
            for form,wall in (("solid",None),("shell10",.1),("shell25",.25)):
                for level in (1,2):
                    # Initial boundary mesh guidance only; convergence must be
                    # tested against refined volume meshes and boundary layers.
                    delta=1/np.sqrt(np.pi*max(frequencies_hz)*4e-7*np.pi*sigma)
                    h=min(.15,delta/radius_m,wall/3 if wall else .15)/level
                    ident=f"{material}-{round(scale*100)}-{form}-h{level}"
                    path=root/(ident+".geo")
                    path.write_text(geometry_text(sigma,wall,h))
                    config={"geometry":path.name,"custom_geo":path.name,
                            "custom_geo_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                            "alpha_m":radius_m,"frequencies_hz":list(sorted(frequencies_hz)),
                            "order":2,"mesh_size":3,"use_pod":False,"timeout_s":1800}
                    plan=root/(ident+".json")
                    plan.write_text(json.dumps(config,indent=2))
                    cases.append({"case_id":ident,"material":material,"conductivity_s_m":sigma,
                        "radius_m":radius_m,"wall_m":None if wall is None else radius_m*wall,
                        "refinement_level":level,"geometry":path.name,"config":plan.name,
                        "status":"PLANNED_NOT_SOLVED"})
    (root/"case-manifest.json").write_text(json.dumps({"case_count":len(cases),
          "model_domain_validated":False,"cases":cases},indent=2))
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--radius-m",type=float,default=.005)
    p.add_argument("--frequencies",nargs="+",type=int,default=[100000,200000,500000,1000000])
    a=p.parse_args()
    print(f"Generated {len(generate(a.output_dir,radius_m=a.radius_m,frequencies_hz=a.frequencies))} unsolved FEM cases")

if __name__=="__main__": main()
