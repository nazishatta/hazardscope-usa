"""Rebuild required model and diagnostic artifacts from frozen datasets.
Run with the server environment; supply a separate PyTorch interpreter.
Existing complete groups are preserved; partial groups require manual review.
"""
from pathlib import Path
import argparse, hashlib, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--torch-python', required=True, type=Path)
    args = p.parse_args()
    torch = args.torch_python.absolute()
    if not torch.is_file(): p.error('PyTorch interpreter not found')
    original='data/usgs_california_bbox_2018_2024.csv'
    cleaned='data/reference_v04/earthquake_only_4019.csv'
    for path, expected in [(original,'5778f1e42163c0ba6941dc7629f244ac50552d65e4ef84fa658687ffec7adadc'),(cleaned,'d71210cfa4efda3f9e91cab7d75a1e3091113fb245d7b9c738d9eeb391e31797')]:
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=expected:
            raise SystemExit('Dataset checksum mismatch: '+path)
    def group(outputs, commands):
        present=[(ROOT/f).is_file() for f in outputs]
        if all(present):
            print('Preserving existing group:',outputs[0],flush=True); return
        if any(present): raise SystemExit('Partial artifact group; review before rebuilding: '+str(outputs))
        for cmd in commands: subprocess.run(cmd,cwd=ROOT,check=True)
        if not all((ROOT/f).is_file() for f in outputs): raise RuntimeError('Incomplete artifact group')
    py=sys.executable
    for source, artifact, report, diag, meta, version in [
        (original,'artifacts/isolation_forest.joblib','artifacts/validation_report.json','artifacts/diagnostics_v02.csv','artifacts/diagnostics_v02.metadata.json','seismic-novelty-v0.1'),
        (cleaned,'artifacts/reference_v04_versioned/isolation_forest.joblib','artifacts/reference_v04_versioned/validation_report.json','artifacts/reference_v04_versioned/diagnostics.csv','artifacts/reference_v04_versioned/diagnostics.metadata.json','seismic-novelty-v0.4')]:
        group([artifact,report],[[py,'-m','ml.train_model','--input',source,'--artifact',artifact,'--report',report,'--model-version',version]])
        group([diag,meta],[[py,'-m','ml.build_diagnostics_v02','--input',source,'--artifact',artifact,'--output',diag,'--metadata',meta]])
    ae='artifacts/autoencoder_v01/reference/'
    group([ae+n for n in ['portable_model.json','evaluation_report.json','reconstruction_scores.csv','training_history.csv']],[[str(torch),'-m','ml.train_autoencoder']])
    print('Required artifact files present. Run integration tests to verify contents.')

if __name__=='__main__': main()
