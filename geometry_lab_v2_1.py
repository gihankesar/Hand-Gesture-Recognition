"""Paired, timed webcam stability experiment. No classifier changes."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import time
import numpy as np
from gesture.local_geometry import extract_local

CONDITIONS = ['Stationary front palm', 'Move left and right', 'Move nearer and farther',
              'Hold roll 45 deg', 'Hold roll 90 deg',
              'Hold sideways 45 deg', 'Hold sideways 90 deg']
MODES = ('image3d', 'world3d')
FIELDS = ['condition','elapsed_s','mode','valid','status','hand','tilt_deg',
          'local_rms','baseline_rms','transform_ms','roll_deg','relative_tilt_deg','normal_z','target_ok']


def rms(a,b):
    return float(np.sqrt(np.mean(np.sum((a-b)**2,axis=1))))


def measure(points):
    start = time.perf_counter()
    local = extract_local(points)
    ms = (time.perf_counter()-start)*1000
    if local is None:
        return None
    return local.coordinates, (np.asarray(points)-local.origin)/local.scale, local.palm_orientation, ms, local.basis


def angles(basis, reference):
    # Project the along-palm axis into the image plane for signed roll.
    y, r = basis[:, 1], reference[:, 1]
    roll = np.degrees(np.arctan2(y[1], y[0])-np.arctan2(r[1], r[0]))
    roll = float((roll+180)%360-180)
    tilt = float(np.degrees(np.arccos(np.clip(np.dot(basis[:,2],reference[:,2]),-1,1))))
    return roll, tilt


class Experiment:
    def __init__(self):
        self.phase='idle'; self.since=0; self.index=0
        self.samples={m:[] for m in MODES}; self.refs={}; self.bases={}
        self.hand=None; self.rows=[]; self.ready=None; self.message=''

    def start(self,now):
        self.__init__(); self.phase='reference'; self.since=now

    def paired(self,hand,data):
        return bool(hand and (self.hand is None or hand==self.hand) and all(data.get(m) is not None for m in MODES))

    def target(self,d):
        roll,tilt=angles(d[4],self.bases['image3d'])
        if self.index<3: return abs(roll)<=20 and tilt<=20
        if self.index<5: return abs(abs(roll)-(45 if self.index==3 else 90))<=15 and tilt<=25
        return abs(tilt-(45 if self.index==5 else 90))<=15 and abs(roll)<=25

    def retry(self,now):
        if self.phase in ('record','ready','review'):
            self.rows=[r for r in self.rows if r['condition']!=CONDITIONS[self.index]]
            self.phase='ready'; self.ready=None; self.since=now

    def advance(self,now):
        self.index+=1; self.ready=None; self.since=now
        self.phase='done' if self.index==len(CONDITIONS) else 'ready'

    def update(self,now,hand,data,status):
        paired=self.paired(hand,data)
        if self.phase=='reference':
            good=paired and data['image3d'][2]<=25
            if good and self.samples['image3d']:
                first=self.samples['image3d'][0]
                roll,tilt=angles(data['image3d'][4],first[4])
                good=abs(roll)<=10 and tilt<=10 and rms(data['image3d'][1],first[1])<=.12
            if not good:
                self.samples={m:[] for m in MODES}; self.hand=None; self.since=now; return
            self.hand=hand
            for m in MODES: self.samples[m].append(data[m])
            if now-self.since>=3 and len(self.samples['image3d'])>=10:
                for m in MODES:
                    self.refs[m]=tuple(np.mean([s[i] for s in self.samples[m]],axis=0) for i in (0,1))
                    u,_,v=np.linalg.svd(np.mean([s[4] for s in self.samples[m]],axis=0))
                    fix=np.diag([1,1,np.linalg.det(u@v)])
                    self.bases[m]=u@fix@v
                self.phase='ready'; self.ready=None
        elif self.phase=='ready':
            if paired and self.target(data['image3d']):
                if self.ready is None: self.ready=now
                if now-self.ready>=1.0: self.phase='record'; self.since=now
            else: self.ready=None
        elif self.phase=='record':
            elapsed=now-self.since
            if elapsed>=5: self.phase='review'; return
            target_ok=paired and self.target(data['image3d'])
            for m in MODES:
                d=data.get(m); valid=hand==self.hand and d is not None
                row=dict(condition=CONDITIONS[self.index],elapsed_s=round(elapsed,4),mode=m,valid=int(valid),status='ok' if valid else ('hand_mismatch' if hand and hand!=self.hand else status if status!='ok' else 'invalid_geometry'),hand=hand or '',target_ok=int(target_ok))
                if valid:
                    roll,tilt=angles(d[4],self.bases[m])
                    row.update(tilt_deg=d[2],local_rms=rms(d[0],self.refs[m][0]),baseline_rms=rms(d[1],self.refs[m][1]),transform_ms=d[3],roll_deg=roll,relative_tilt_deg=tilt,normal_z=d[4][2,2])
                self.rows.append(row)

    def prompt(self,now):
        if self.phase=='idle': return 'S: start | Q: quit'
        if self.phase=='done': return 'Complete. Results saved. Q: quit | S: new run'
        if self.phase=='reference': return f'PALM toward camera, fingers UP. Hold still: {min(3,now-self.since):.1f}/3s'
        if self.phase=='review':
            rows=[r for r in self.rows if r['condition']==CONDITIONS[self.index] and r['mode']=='image3d']
            pct=100*sum(r['target_ok'] for r in rows)/max(1,len(rows))
            return f'Target coverage {pct:.0f}% | N: accept | R: retry'
        return f'{self.index+1}/7 {self.phase}: {CONDITIONS[self.index]}'+(f' | {max(0,5-(now-self.since)):.1f}s' if self.phase=='record' else ' | K: skip')


def save(exp,complete):
    folder=Path(__file__).parent/'benchmarks'; folder.mkdir(exist_ok=True)
    path=folder/f'geometry_guided_{datetime.now():%Y%m%d_%H%M%S_%f}{"" if complete else "_partial"}.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader(); writer.writerows(exp.rows)
    print('\nSaved:',path)
    for condition in CONDITIONS:
        for mode in MODES:
            rows=[r for r in exp.rows if r['condition']==condition and r['mode']==mode]
            valid=[r for r in rows if r['valid']]
            if not rows: continue
            print(f'{condition} | {mode} | valid {len(valid)}/{len(rows)}')
            for field in ('baseline_rms','local_rms','transform_ms','tilt_deg'):
                if valid:
                    a=np.array([r[field] for r in valid]); print(f'  {field}: mean={a.mean():.4f} median={np.median(a):.4f} max={a.max():.4f} sd={a.std():.4f}')


def main():
    import cv2
    import mediapipe as mp
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--model',default=str(Path(__file__).with_name('hand_landmarker.task')))
    args=parser.parse_args()
    vision=mp.tasks.vision
    opts=vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=args.model),running_mode=vision.RunningMode.VIDEO,num_hands=2)
    cam=cv2.VideoCapture(args.camera); exp=Experiment(); saved=False; stamp=-1
    try:
        if not cam.isOpened(): raise RuntimeError('Cannot open camera')
        with vision.HandLandmarker.create_from_options(opts) as detector:
            while True:
                ok,frame=cam.read()
                if not ok: break
                now=time.perf_counter(); stamp=max(stamp+1,int(now*1000)); h,w=frame.shape[:2]
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),stamp)
                hand=None; data={}; status='no_hand' if not result.hand_landmarks else 'multiple_hands'
                if len(result.hand_landmarks)==1:
                    lm=result.hand_landmarks[0]
                    if result.handedness and result.handedness[0]: hand=result.handedness[0][0].category_name
                    status='ok' if hand else 'missing_handedness'
                    data['image3d']=measure([(p.x*w,p.y*h,p.z*w) for p in lm])
                    if result.hand_world_landmarks: data['world3d']=measure([(p.x,p.y,p.z) for p in result.hand_world_landmarks[0]])
                    for p in lm: cv2.circle(frame,(int(p.x*w),int(p.y*h)),3,(0,220,255),-1)
                exp.update(now,hand,data,status)
                if exp.phase=='done' and not saved: save(exp,True); saved=True
                panel=np.zeros((235,w,3),dtype=np.uint8)
                cv2.putText(panel,exp.prompt(now),(8,25),0,.48,(255,255,255),1)
                cv2.putText(panel,'Same hand and finger pose throughout. Q: quit',(8,50),0,.48,(255,255,255),1)
                for i,m in enumerate(MODES):
                    d=data.get(m); msg=f'{m}: unavailable'
                    if d is not None:
                        msg=f'{m}: tilt {d[2]:.1f} deg'
                        if m in exp.refs and hand==exp.hand: msg+=f' | local RMS {rms(d[0],exp.refs[m][0]):.4f}'
                    cv2.putText(panel,msg,(8,80+i*25),0,.5,(100,230,180),1)
                # Schematic target: fingers up, roll in either direction, or edge-on.
                idx=exp.index if exp.index<7 else 0
                instruction=['KEEP reference pose; do not flip hand','Move left/right continuously; same palm','Move near/far continuously; same palm','Tilt fingers diagonally; palm toward camera','Fingers horizontal; palm toward camera','Fingers up; turn palm halfway away','Fingers up; show narrow edge of hand'][idx]
                cv2.putText(panel,instruction,(8,135),0,.46,(255,255,255),1)
                d=data.get('image3d')
                if d is not None and exp.bases:
                    roll,tilt=angles(d[4],exp.bases['image3d'])
                    cv2.putText(panel,f'Roll {roll:+.1f} | relative tilt {tilt:.1f} | normal Z {d[4][2,2]:+.2f}',(8,160),0,.48,(100,230,180),1)
                angle=45 if idx==3 else 90 if idx==4 else 0
                t=np.radians(angle); center=np.array([w-65,197]); axis=np.array([np.sin(t),-np.cos(t)])
                across=np.array([np.cos(t),np.sin(t)])*(.7 if idx==5 else .12 if idx==6 else 1)
                corners=np.array([center+axis*a+across*b for a,b in [(-15,-12),(15,-12),(15,12),(-15,12)]],np.int32)
                cv2.polylines(panel,[corners],True,(100,230,180),2)
                for offset in [-9,-3,3,9]:
                    cv2.line(panel,tuple((center+axis*15+across*offset).astype(int)),tuple((center+axis*31+across*offset).astype(int)),(100,230,180),2)
                cv2.putText(panel,'R: retry condition | N: accept | K: skip',(8,205),0,.46,(255,255,255),1)
                cv2.imshow('Geometry stability benchmark V2.1',np.vstack((frame,panel)))
                key=cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                if key==ord('r'): exp.retry(now)
                if key==ord('n') and exp.phase=='review': exp.advance(now)
                if key==ord('k') and exp.phase=='ready': exp.advance(now)
                if key==ord('s') and exp.phase in ('idle','done','failed'): exp.start(time.perf_counter()); saved=False
    finally:
        cam.release(); cv2.destroyAllWindows()
        if exp.rows and not saved: save(exp,False)

if __name__=='__main__': main()
