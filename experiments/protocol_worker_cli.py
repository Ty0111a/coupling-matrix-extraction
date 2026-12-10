"""Private entry point for one protocol job."""
import json
import sys
from pathlib import Path
import torch
from pipeline.protocol_worker import run_job

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

if __name__ == '__main__':
    result = Path(run_job(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))))
    status = json.loads(result.read_text(encoding='utf-8'))['status']
    sys.exit(0 if status == 'completed' else 1)
