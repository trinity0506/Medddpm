import nibabel as nib
import numpy as np
import os

results_dir = '/data06/xiwenyu/med-ddpm/results_test'
for model in ['model30', 'model54', 'model62']:
    print(f'=== {model} ===')
    for mod in ['t1', 't1ce', 't2', 'flair']:
        path = os.path.join(results_dir, f'{model}_{mod}.nii.gz')
        img = nib.load(path)
        data = img.get_fdata()
        print(f'  {mod}: shape={data.shape}, mean={data.mean():.3f}, std={data.std():.3f}, min={data.min():.3f}, max={data.max():.3f}')
    print()