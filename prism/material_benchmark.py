"""Grouped material-classification baseline; synthetic demo is not experimental evidence."""
import argparse
import json
from pathlib import Path

import numpy as np
from .solver_benchmark import sphere_tensor


def synthetic_dataset(seed=42):
    rng = np.random.default_rng(seed)
    frequencies = np.array([10000, 100000, 500000, 1000000, 5000000, 13560000])
    raw, tensor, labels, groups, forms = [], [], [], [], []
    # Same exterior radius/conductivity for paired solid and hollow proxy cases.
    # The hollow model is deliberately a surrogate, NOT a shell FEM solution.
    t = np.arange(128) / 128
    carrier = np.exp(2j * np.pi * 8 * t)
    for label, conductivity in [('aluminium', 35e6), ('brass', 15e6), ('copper', 58e6)]:
        for i in range(24):
            radius = rng.uniform(.004, .009)
            sigma = conductivity * rng.uniform(.8, 1.2)
            wall = radius * rng.uniform(.08, .3)
            base = sphere_tensor(frequencies, radius, sigma)
            delta = 1 / np.sqrt(np.pi * frequencies * 4e-7 * np.pi * sigma)
            for form in ('solid', 'hollow_proxy'):
                m = base if form == 'solid' else base * (1 - np.exp(-2 * wall / delta))[:, None, None]
                for repeat in range(2):
                    scale = np.max(np.abs(m))
                    observed = m + np.eye(3) * (rng.normal(size=(len(frequencies), 1, 1)) + 1j*rng.normal(size=(len(frequencies), 1, 1))) * scale * .003
                    z = observed[:, 0, 0] * 1e5
                    phase = rng.uniform(-np.pi, np.pi, (len(frequencies), 1))
                    tx = .02 * carrier * np.exp(1j * phase)
                    rx = tx * z[:, None]
                    wave = np.stack([rx.real, tx.real], axis=1) + rng.normal(0, 2e-6, (len(frequencies), 2, 128))
                    raw.append(wave); tensor.append(observed); labels.append(label)
                    groups.append(f'{label}-{i}'); forms.append(form)
    return dict(frequencies_hz=frequencies, raw=np.array(raw), tensor=np.array(tensor), labels=np.array(labels), groups=np.array(groups), forms=np.array(forms), source=np.array('synthetic_solid_sphere_and_hollow_proxy'))


def feature_sets(raw, tensor):
    raw = np.asarray(raw, float); tensor = np.asarray(tensor, complex)
    if raw.ndim != 4 or raw.shape[2] != 2 or tensor.shape != (*raw.shape[:2], 3, 3):
        raise ValueError('expected raw (N,F,2,S), tensor (N,F,3,3)')
    if not np.isfinite(raw).all() or not np.isfinite(tensor).all():
        raise ValueError('nonfinite dataset')
    n = len(raw)
    if n == 0 or raw.shape[-1] != 128:
        raise ValueError('baseline requires 128-sample coherent eight-cycle windows')
    flat = lambda a: a.reshape(n, -1)
    complex_features = lambda a: np.concatenate([flat(a.real), flat(a.imag)], axis=1)
    z = np.fft.rfft(raw, axis=-1)[..., 8]
    if np.any(abs(z[:, :, 1]) < 1e-8):
        raise ValueError('missing current reference')
    ratio = z[:, :, 0] / z[:, :, 1]
    x = raw[:, :, 0, :]
    engineered = np.stack([x.mean(-1), x.std(-1), np.max(abs(x), -1), np.mean(abs(np.diff(x, axis=-1)), -1)], -1)
    components = tensor[:, :, [0,1,2,0,0,1], [0,1,2,1,2,2]]
    if not np.allclose(tensor, tensor.swapaxes(-1,-2), atol=1e-15, rtol=1e-7):
        raise ValueError('tensor must be symmetric')
    # Real and imaginary parts are separate symmetric matrices. No arbitrary eigenvalue pairing.
    eig = np.concatenate([np.linalg.eigvalsh(tensor.real), np.linalg.eigvalsh(tensor.imag)], -1)
    features = {'E1_raw':flat(raw), 'E2_engineered':flat(engineered), 'E3_complex_ratio':complex_features(ratio), 'E4_tensor':complex_features(components), 'E5_eigenvalues':flat(eig)}
    features['E6_fusion'] = np.concatenate(list(features.values()), axis=1)
    return features


def benchmark(data, seed=42):
    from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    y = data['labels']; groups = data['groups']; forms = data['forms']; f = data['frequencies_hz']
    if len(y)!=len(groups) or len(y)!=len(forms) or len(y)!=len(data['raw']) or len(f)!=data['raw'].shape[1]:
        raise ValueError('dataset identity mismatch')
    if any(len(set(y[groups==g]))!=1 for g in set(groups)):
        raise ValueError('mixed labels in physical group')
    classes = sorted(set(y.tolist()))
    splits = list(StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups))
    out = {}
    for band, mask in [('all',np.ones(len(f),bool)),('low',f<=100000),('high',f>=1000000)]:
        if not mask.any(): continue
        Xs = feature_sets(data['raw'][:,mask],data['tensor'][:,mask])
        out[band] = {}
        for name,X in Xs.items():
            pred = np.empty_like(y); seen = np.zeros(len(y),bool)
            for tr,te in splits:
                if set(groups[tr]) & set(groups[te]) or set(y[tr])!=set(classes):
                    raise ValueError('invalid grouped split')
                model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=seed))
                model.fit(X[tr],y[tr]); pred[te]=model.predict(X[te]); seen[te]=True
            if not seen.all(): raise ValueError('incomplete held-out predictions')
            out[band][name] = {'macro_f1':float(f1_score(y,pred,average='macro')), 'balanced_accuracy':float(balanced_accuracy_score(y,pred)), 'confusion_matrix':confusion_matrix(y,pred,labels=classes).tolist(), 'by_form':{str(s):float(f1_score(y[forms==s],pred[forms==s],average='macro',labels=classes,zero_division=0)) for s in sorted(set(forms))}}
    return {'source':str(data['source'].item()), 'physical_accuracy_validated':False, 'classes':classes, 'n_rows':len(y),'n_groups':len(set(groups)), 'split':'4-fold stratified grouped; identical folds for all features and bands', 'results':out}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--dataset',help='NPZ with raw/tensor/labels/groups/forms/frequencies_hz/source; no pickles')
    args=p.parse_args()
    root=Path(args.output_dir); root.mkdir(parents=True,exist_ok=False)
    if args.dataset:
        with np.load(args.dataset,allow_pickle=False) as source: data={k:source[k] for k in source.files}
    else:
        data=synthetic_dataset()
    np.savez_compressed(root/'dataset.npz',**data)
    result=benchmark(data)
    (root/'benchmark.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k!='results'},indent=2))

if __name__=='__main__': main()
