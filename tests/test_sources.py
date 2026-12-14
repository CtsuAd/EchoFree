import json
from pathlib import Path
from echofree.corpus import read_csv, INDEX, validate, CFG
from echofree.mix import recipes

def test_isolation():
    rows=read_csv(INDEX)
    validate(rows)
    sources={r['path']:r for r in rows}
    rooms=set()
    speakers=set()
    for split in ['val','test']:
        items=json.loads(Path('configs/'+split+'.json').read_text())
        assert items==list(recipes(split))
        people=set()
        groups={}
        for r in items:
            assert r['split']==split
            assert len(set(r['speakers']))==2
            assert all(groups.setdefault(w,r['group'])==r['group'] for w in r['speakers'])
            people.update(r['speakers'])
            for p,a,b in r['far']+r['near']:
                assert sources[p]['split']==split and 0<=a<b<=int(sources[p]['n'])
        shared={r['room_seed'] for r in items}
        assert not shared.intersection(rooms)
        assert not people.intersection(speakers)
        assert len(people)==2*CFG[split+'_pairs']
        speakers.update(people)
        rooms.update(shared)
    assert not set(CFG['demo']).intersection(speakers)
    assert not set(2*(CFG['seed']['train']+10000+i) for i in range(CFG['train_examples'])).intersection(rooms)
    assert len({r['sha256'] for r in read_csv('configs/rooms.csv')})==20
