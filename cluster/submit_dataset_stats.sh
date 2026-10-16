#!/usr/bin/env bash
set -euo pipefail
cd /home/h/hongshan/cp4281/as3
gpu_request="${1:-gpu:a100-40:1}"
case "$gpu_request" in
    gpu:a100-40:1|gpu:a100-80:1|gpu:h100-47:1|gpu:h100-96:1|gpu:h200-141:1) ;;
    *) printf 'Use a supported typed single-GPU request.\n' >&2; exit 2 ;;
esac
bash -n cluster/dataset_stats.sbatch
mkdir -p outputs/dataset_stats/logs
exec 9>outputs/dataset_stats/submit.lock
flock -n 9
active="$(squeue --noheader --user="$USER" --name=as3_stats --format='%A')"
if [[ -n "$active" ]]; then
    printf 'A dataset-statistics job is already queued/running: %s\n' "$active" >&2
    exit 1
fi
python3 - <<'PY'
import hashlib
import json
from pathlib import Path
import shutil

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

root = Path('outputs/dataset_stats')
sources = ['analyze_dataset.py', 'analyze_pilot.py']
verification = json.loads(Path('outputs/final_render/verification_summary.json').read_text())
repro = json.loads(Path('outputs/repro_check/result.json').read_text())
if not verification['all_pairs_complete'] or verification['verified_pairs'] != 12500:
    raise ValueError('Formal pair verification must pass first')
if not repro['all_above_40_db'] or not repro['original_images_and_json_unchanged']:
    raise ValueError('All five reproduction checks must pass first')
request = {'formal_manifest_sha256': digest(Path('outputs/final_render/manifest.json')),
           'source_sha256': {name: digest(Path(name)) for name in sources}}
path = root/'request.json'
if path.exists():
    if json.loads(path.read_text()) != request:
        raise ValueError('Analysis request/code differs from existing run; preserve prior artifacts first')
else:
    (root/'source').mkdir(exist_ok=True)
    for name in sources:
        shutil.copyfile(name, root/'source'/name)
    path.write_text(json.dumps(request, indent=2)+'\n', encoding='utf-8')
print('Dataset analysis prepared: all 12500 source images; no new renders', flush=True)
PY
job_ref="$(sbatch --parsable --gres="$gpu_request" cluster/dataset_stats.sbatch)"
printf '%s\t%s\n' "$job_ref" "$gpu_request" >> outputs/dataset_stats/submissions.tsv
printf 'Submitted dataset statistics: %s\n' "$job_ref"
printf 'Summary: outputs/dataset_stats/dataset_report.md\n'
