"""Reuse frozen 0/5/20-page runs with the same visual memory as 50-page adaptation."""
from acl_ol_memory import runtime,prepare_panels,OUT,D,OL,SEEDS,sha,save,load,torch,Path,build,retrieve,predict,score


def run():
    data=runtime()
    main,extra=prepare_panels(data)
    dest=OUT/'low'
    cases=[(240,0),(480,0),(480,5),(480,20)]
    spec=dict(runner=sha(Path(__file__)),memory=sha(Path(__file__).with_name('acl_ol_memory.py')),main=sha(D/'manifest.json'),rep=sha(D/'replication/manifest.json'),cases=list(map(list,cases)),seeds=SEEDS)
    if (dest/'protocol.json').exists():assert load(dest/'protocol.json')==spec
    else:save(dest/'protocol.json',spec)
    for n,k in cases:
        for seed in SEEDS:
            folder=dest/f'{n}_{k}'/str(seed)
            if (folder/'result.json').exists():continue
            ids=sum(data.man['supports'][OL][str(seed)][:k],[]) if k else data.man['folds'][OL]['train'][str(n)]
            source=D/'runs'/OL/f'{seed}_{n}'/'grammar'/(f'shot{k}' if k else 'source')
            meta=load(source/'result.json')
            assert ids==meta['train'] and meta['checkpoint']==sha(source/'selected.pt')
            if not k:assert all(data.rows[i]['dataset']!=OL for i in ids)
            assert not set(ids)&set(main+extra)
            memory=retrieve(data,ids,main+extra)
            model=build('grammar',seed)
            model.load_state_dict(torch.load(source/'selected.pt',map_location='cpu',weights_only=True)['model'])
            pred=predict(data,main+extra,model,memory)
            result=dict(source=meta['checkpoint'],support=ids,threshold=meta['threshold'],hashes={})
            for panel,items in [('main',main),('extra',extra)]:
                subset={i:pred[i] for i in items}
                total,pages=score(data.rows,subset,data.gold,meta['threshold'])
                assert total['reference']==(1798 if panel=='main' else 12976)
                save(folder/(panel+'.json'),subset)
                result['hashes'][panel]=sha(folder/(panel+'.json'))
                result[panel]=dict(total=total,pages=pages)
                print(seed,n,k,panel,round(total['event_f1'],3),flush=True)
            save(folder/'result.json',result)

if __name__=='__main__':run()
