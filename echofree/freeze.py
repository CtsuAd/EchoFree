"""Record the validation decision once, before evaluating the held-out set."""
from datetime import datetime,timezone
import json
from pathlib import Path
from .evaluate import signatures
from .fetch import checksum

WEIGHTS='weights/echofree.pt'
CHOICE='voice'
def freeze():
    lock=Path('configs/frozen.json')
    if lock.exists(): raise FileExistsError('Use a separate experiment directory for a new study.')
    chosen=Path('runs')/CHOICE/'best.pt'
    path=Path(WEIGHTS)
    path.parent.mkdir(exist_ok=True)
    if path.exists() and checksum(path)!=checksum(chosen): raise FileExistsError(path)
    path.write_bytes(chosen.read_bytes())
    record=dict(utc=datetime.now(timezone.utc).isoformat(),run=CHOICE,
                decision='Choose local decoder, 96 units and voice weight 2. Among comparable validation models it preserves the most near speech at the fifth percentile and in the long room. Accept lower SI-SDR improvement than the unweighted local model.',
                validation_audit=checksum('results/validation_words.csv'),
                files=signatures(WEIGHTS))
    lock.write_text(json.dumps(record,indent=2)+'\n')
    print(lock.read_text())
if __name__=='__main__': freeze()
