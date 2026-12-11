"""Grid-search the classical parameters on the VALIDATION split (never the test split).
Run from the repo root:  python scripts/tune_classical.py"""
import sys,glob,os,itertools; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
import numpy as np, pandas as pd
from multiprocessing import Pool
from src.io import load_image, load_gt_mask
from src.preprocess import subtract_background, smooth
from src.classical import segment
from src.evaluate import evaluate
files=sorted(glob.glob('data/validation/images/*.tif')); os.makedirs('results/tune_cache',exist_ok=True)
def bg(f):
    stem=os.path.basename(f)[:-4]; c=f'results/tune_cache/{stem}.npy'
    if not os.path.exists(c): np.save(c,subtract_background(load_image(f),'rolling_ball',50))
    return stem
def score(args):
    f,pre,sg,md=args; stem=os.path.basename(f)[:-4]
    raw=load_image(f); x=np.load(f'results/tune_cache/{stem}.npy') if pre=='rolling' else raw
    x=smooth(x,sg) if sg>0 else x
    gt=load_gt_mask(f'data/validation/masks/{stem}.png')
    r=evaluate(gt,segment(x,min_distance=md)); r.update(pre=pre,sigma=sg,min_dist=md); return r
if __name__=='__main__':
    with Pool(4) as p:
        p.map(bg,files)
        jobs=[(f,pre,sg,md) for pre,sg,md in itertools.product(['none','rolling'],[0,1],[5,7,9,11,13,15]) for f in files]
        df=pd.DataFrame(p.map(score,jobs,chunksize=10))
    g=df.groupby(['pre','sigma','min_dist']).agg(f1=('f1','mean'),prec=('precision','mean'),rec=('recall','mean'),miou=('mean_matched_iou','mean'),cnt_err=('count_error','sum'),n_gt=('n_gt','sum'),dice=('pixel_dice','mean')).reset_index()
    print(g.sort_values('f1',ascending=False).round(3).to_string(index=False)); g.to_csv('results/tune_val.csv',index=False)
