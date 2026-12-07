#!/usr/bin/env python3
"""Render three newly recorded successful LIBERO Qwen E1 5k trajectories."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import imageio.v2 as imageio
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0, '/root/.codex/skills/nature-figure/scripts')
from audit_panel_alignment import require_matplotlib_panel_alignment

HERE = Path(__file__).resolve().parent
RUN = HERE / 'success_visuals_20261030/eval_runs/qwen_e1_5000_new_success_video/t3e1_seed0_chunk8_gpu6_20261030/suites/libero_10'
OUT = HERE / 'figures'
FRAMES = HERE / 'success_visuals_20261030/frames'
CHECKPOINT = Path('/data/models/AcrossWAM2.0/results/acrosswam2/e1_a10040_s0+acrosswam2_libero_e1_a10040_s0/final_model/pytorch_model.pt')

mpl.rcParams.update({'font.family':'sans-serif',
                     'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
                     'font.size':7.0,'pdf.fonttype':42,'svg.fonttype':'none'})


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def video_length(path: Path) -> int:
    raw = subprocess.check_output([
        'ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=nb_frames','-of','json',str(path)],text=True)
    return int(json.loads(raw)['streams'][0]['nb_frames'])


def main() -> None:
    inventory = json.loads((RUN/'video_inventory.json').read_text())
    rows = [json.loads(x) for x in (RUN/'episodes.jsonl').read_text().splitlines()]
    if len(inventory)!=3 or {(r['task_id'],r['episode_idx']) for r in rows}!={(i,0) for i in range(3)}:
        raise ValueError('Expected first three tasks, episode 0, exactly once')
    if any(not r['success'] for r in rows) or any(not item['success'] for item in inventory):
        raise ValueError('A selected trajectory is not a success')
    if json.loads((RUN/'summary.json').read_text())['total_successes']!=3:
        raise ValueError('Summary does not confirm all three successes')
    OUT.mkdir(exist_ok=True)
    FRAMES.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(7.15,3.37),facecolor='white')
    axes=[]
    receipt={'scope':'new Qwen E1 5000-step qualitative rerun, separate from mature 25k three-seed cohort',
             'checkpoint_sha256':sha(CHECKPOINT),'episodes':[]}
    for task in range(3):
        item=next(r for r in inventory if r['task_id']==task)
        path=Path(item['video'])
        n=video_length(path)
        indices=[0,round((n-1)/3),round(2*(n-1)/3),n-1]
        reader=imageio.get_reader(str(path),format='ffmpeg')
        decoded=[]
        for j,index in enumerate(indices):
            frame=reader.get_data(index)
            file=FRAMES/f'task{task:02d}_episode000_frame{index:04d}.png'
            imageio.imwrite(file,frame)
            decoded.append((frame,file))
        reader.close()
        receipt['episodes'].append({'task_id':task,'episode_idx':0,'success':True,
                                    'video':str(path),'video_sha256':sha(path),
                                    'frame_count':n,'selected_frame_indices':indices,
                                    'frame_png_sha256':[sha(file) for _,file in decoded]})
        fig.text(.013,.74-task*.235,f'Task {task}\nSUCCESS',fontsize=6.8,
                 color='#2d6a4d',weight='bold',va='center')
        for col,(frame,_) in enumerate(decoded):
            ax=fig.add_axes([.12+col*.213,.61-task*.235,.202,.205])
            ax.imshow(frame,interpolation='nearest')
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_color('#a9b5c1');spine.set_linewidth(.5)
            axes.append(ax)
    for col,label in enumerate(['Start','One-third','Two-thirds','End']):
        fig.text(.12+col*.213+.101,.85,label,fontsize=7.0,ha='center',color='#183047',weight='bold')
    fig.text(.014,.966,'New successful Qwen E1 5k rollouts | LIBERO-10',
             fontsize=8.4,weight='bold',color='#183047',va='top')
    fig.text(.12,.087,'Each panel is an unaltered decoded frame (main and wrist views); simulator seed 0, episode 0.',
             fontsize=6.7,color='#435568')
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,json_out=OUT/'libero_qwen_e1_success_rollouts.alignment.json',
        overlay_svg=OUT/'libero_qwen_e1_success_rollouts.alignment.svg',
        row_groups=[['abcdefghijkl'[i] for i in range(r*4,(r+1)*4)] for r in range(3)],
        column_groups=[['abcdefghijkl'[i] for i in range(c,12,4)] for c in range(4)],
        strict=True,tolerance_pt=1.5,gutter_tolerance_pt=1.5)
    fig.savefig(OUT/'libero_qwen_e1_success_rollouts.pdf',bbox_inches='tight',pad_inches=.035)
    fig.savefig(OUT/'libero_qwen_e1_success_rollouts.svg',bbox_inches='tight',pad_inches=.035)
    fig.savefig(OUT/'libero_qwen_e1_success_rollouts.png',dpi=320,bbox_inches='tight',pad_inches=.035)
    fig.savefig(OUT/'libero_qwen_e1_success_rollouts.tiff',dpi=600,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)
    (OUT/'libero_qwen_e1_success_rollouts_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'status':'PASS_3_NEW_SUCCESS_ROLLOUTS','frames':12,
                      'figure':str(OUT/'libero_qwen_e1_success_rollouts.pdf')}))


if __name__=='__main__':
    main()
