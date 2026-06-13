import pandas as pd
import os

systems = {
    'desmond_md_job_s9_16685':  'S9-Control',
    'desmond_md_S9_25576':      'S9-Hit1',
    'desmond_md_S9_77023':      'S9-Hit2',
    'desmond_md_job_S9':        'S9-Hit3',
    'desmond_md_c1':            'C1-Control',
    'desmond_md_c1_48615':      'C1-Hit1',
    'desmond_md_c1_58788':      'C1-Hit2',
    'desmond_md_c1_74580':      'C1-Hit3',
    'desmond_md_as48':          'As48-Control',
    'desmond_md_as48_57135':    'As48-Hit1',
    'desmond_md_as48_93466':    'As48-Hit2',
    'desmond_md_as48_98314':    'As48-Hit3',
    'desmond_md_en020':         'EN020-Control',
    'desmond_md_en020_38898':   'EN020-Hit1',
    'desmond_md_en020_41715':   'EN020-Hit2',
    'desmond_md_en020_60585':   'EN020-Hit3',
}

cols = {
    'r_psp_MMGBSA_dG_Bind':         'ΔGbind Total',
    'r_psp_MMGBSA_dG_Bind_Coulomb': 'Coulomb',
    'r_psp_MMGBSA_dG_Bind_vdW':     'vdW',
    'r_psp_MMGBSA_dG_Bind_Lipo':    'Lipo',
    'r_psp_MMGBSA_dG_Bind_Hbond':   'Hbond',
    'r_psp_MMGBSA_dG_Bind_Solv_GB': 'Solv_GB',
}

rows = []
base = '.'

for folder, name in systems.items():
    csv_path = os.path.join(base, folder, 'mmgbsa_last200ns-prime-out.csv')
    if not os.path.exists(csv_path):
        print(f"MISSING: {csv_path}")
        continue

    # force numeric conversion, non-numeric become NaN and are skipped
    df = pd.read_csv(csv_path)
    for raw in cols:
        df[raw] = pd.to_numeric(df[raw], errors='coerce')

    row = {'System': name}
    for raw, label in cols.items():
        m = df[raw].mean(skipna=True)
        s = df[raw].std(skipna=True)
        row[label] = f"{m:.2f} ± {s:.2f}"
    rows.append(row)

result = pd.DataFrame(rows)
result.to_csv('mmgbsa_table_all_systems.csv', index=False)
print("\n✓ Saved to mmgbsa_table_all_systems.csv\n")
print(result.to_string(index=False))