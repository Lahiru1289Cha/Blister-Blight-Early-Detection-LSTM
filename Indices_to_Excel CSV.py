import pandas as pd

SRC = r'C:\Users\Admin\Hatton_Pixels_2026oct.csv'
OUT = r'C:\Users\Admin\Hatton_Normalized_AnomaliesFeb.xlsx'

raw = pd.read_csv(SRC)
keep = ['X', 'Y', 'Date', 'Field_ID']          # not scaled
num = [c for c in raw.columns if c not in keep]

norm = raw.copy()
lo, hi = raw[num].min(), raw[num].max()
norm[num] = (raw[num] - lo).div((hi - lo).replace(0, pd.NA)).fillna(0)  

low_is_stress  = ['NDVI', 'RENDVI', 'NDMI', 'REIP', 'CIRE']
high_is_stress = ['DSI', 'SWIR_Ratio', 'GLCM_Contrast', 'LST']
parts = [1 - norm[c + '_Zscore'] for c in low_is_stress] + \
        [norm[c + '_Zscore'] for c in high_is_stress]
norm['Anomalous_Risk_Score'] = pd.concat(parts, axis=1).mean(axis=1)

with pd.ExcelWriter(OUT) as xl:
    raw.to_excel(xl, sheet_name='Raw', index=False)
    norm.to_excel(xl, sheet_name='Normalized', index=False)
print('Saved', OUT, '-', len(raw), 'rows')
