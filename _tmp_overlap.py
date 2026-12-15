import joblib
import pandas as pd
from ids_core import config as C

mirai = joblib.load('outputs/extracted_flows/mirai_botnet_flows.joblib')
feats = list(C.FEATURES)

# All CIC normal flows from every day
cic_frames = []
for name in ['Monday', 'Tuesday', 'Wednesday-workingHours', 'Thursday', 'Friday']:
    try:
        df = joblib.load(f'outputs/extracted_flows/{name}-WorkingHours_flows.joblib'
                         if name != 'Wednesday-workingHours' else
                         'outputs/extracted_flows/Wednesday-workingHours_flows.joblib')
    except Exception as e:
        print('skip', name, e)
        continue
    cic_frames.append(df[df['category'] == 'normal'])
cic = pd.concat(cic_frames, ignore_index=True)
print(f'CIC normal rows: {len(cic):,}')

def keyset(df):
    return set(df[feats].astype(str).agg('|'.join, axis=1))

mk = keyset(mirai)
ck = keyset(cic)
overlap = mk & ck
print(f'Mirai vectors      : {len(mk):,}')
print(f'CIC normal vectors : {len(ck):,}')
print(f'Overlap            : {len(overlap):,}  ({len(overlap)/max(len(mk),1)*100:.2f}% of Mirai)')
print(f'Mirai rows affected: {int(mirai[feats].astype(str).agg("|".join,axis=1).isin(overlap).sum()):,}')
