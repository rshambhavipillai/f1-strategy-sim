import json,time,urllib.request,urllib.error,pathlib,sys
D=pathlib.Path(__file__).parent/'cache'; D.mkdir(exist_ok=True); B='https://api.openf1.org/v1/'
def get(name,q):
    f=D/f'{name}.json'
    if f.exists(): return json.loads(f.read_text())
    for a in range(6):
        try:
            time.sleep(.4)
            d=json.loads(urllib.request.urlopen(B+q,timeout=40).read()); f.write_text(json.dumps(d)); return d
        except urllib.error.HTTPError as e:
            if e.code==404: f.write_text('[]'); return []
            time.sleep(2*(a+1))
        except Exception as e: time.sleep(2*(a+1)); err=e
    print('FAIL',q); return []
if __name__=='__main__':
    t=time.time()
    for y in (2026,2025):
        s=get(f'sessions{y}',f'sessions?year={y}&session_name=Race')
        if y==2026: print(y,len(s),[(x['location'],x['is_cancelled']) if 'is_cancelled' in x else x['location'] for x in s])
        for x in s:
            for e in ('laps','stints','pit','race_control','session_result','starting_grid','drivers'):
                if time.time()-t>float(sys.argv[1] if len(sys.argv)>1 else 3000): print('time; rerun'); sys.exit()
                get(f"{x['session_key']}_{e}",f"{e}?session_key={x['session_key']}")
    print('done')
