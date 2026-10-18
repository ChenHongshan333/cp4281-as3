#!/usr/bin/env bash
# Reuse existing bundled Python packages; no installation or rendering.
set -euo pipefail
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/part1_external_audit/logs
exec 9>outputs/part1_external_audit/submit.lock
flock -n 9
if [[ -n "$(squeue --noheader --user="$USER" --name=as3_p1audit --format='%A')" ]]; then
    printf 'A Part 1 external audit is already queued/running.\n' >&2
    exit 1
fi
python3 - <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
root = Path('outputs/part1_external_audit')
paths = [Path('outputs/final_render/manifest.json'), Path('outputs/dataset_stats/dataset_summary.json'),
         Path('outputs/repro_check/selection.json'), Path('outputs/repro_check/result.json'),
         Path('outputs/pilot_01/pilot_stats.json'), Path('outputs/pilot_final/pilot_stats.json')]
paths += [Path(f'outputs/dataset_stats/{s}/per_image_stats.json') for s in ('train','validation','test','ood')]
paths += [Path(f'outputs/dataset_stats/{s}/parameter_distributions.json') for s in ('train','validation','test','ood')]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
source = Path('verify_part1_external.py')
request = {'verifier_sha256': sha(source), 'baseline_sha256': {p.as_posix(): sha(p) for p in paths}}
saved = root/'request.json'
if saved.exists() and json.loads(saved.read_text()) != request:
    raise ValueError('Existing audit request differs; preserve the prior run before changing it')
(root/'source').mkdir(exist_ok=True)
shutil.copyfile(source, root/'source/verify_part1_external.py')
saved.write_text(json.dumps(request, indent=2)+'\n', encoding='utf-8')
PY
job_ref="$(sbatch --parsable cluster/part1_audit.sbatch)"
printf '%s\n' "$job_ref" >> outputs/part1_external_audit/job_ids.txt
printf 'Submitted standalone Part 1 audit: %s\n' "$job_ref"
