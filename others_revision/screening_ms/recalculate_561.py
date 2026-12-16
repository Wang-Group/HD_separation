"""Recalculate all initial screening coefficients from the archived spectra.

Use Python with NumPy and SciPy. Supply Figure1.zip as downloaded (no extraction).
The input files specify the measurement windows and calibration for each run.
"""
from pathlib import Path
import json,re,csv
base=Path(__file__).resolve().parent
import argparse
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('archive',type=Path,help='Figure1.zip')
cli.add_argument('--targets',type=Path,help='Screening or ML CSV to compare against')
cli.add_argument('--out',type=Path,default=Path('recalculated_561.csv'))
args=cli.parse_args()
if not __debug__:raise RuntimeError('Run with assertions enabled')
import numpy as np,io,collections,functools
from datetime import datetime as dt
from zipfile import ZipFile
from verify_injections import check,standards,net,read_signal
z=ZipFile(args.archive)
def readtargets(p):
 with p.open(encoding='utf-8-sig')as f:
  rows=list(csv.DictReader(f))
  x={r['sample']:float(r['separation_coefficient'])for r in rows}
  assert len(x)==len(rows)
  return x
ledger=json.loads((base/'match_basis.json').read_text(encoding='utf8'))
targets={k:None for k in ledger}
assert len(targets)==561
def rows(archive,name):return list(csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig'))))
idx={r['sample']:r for r in rows(z,'Figure1/screening_injections.csv')}
raw='Figure1/data/Raw_data/MS_data/0-initial/'
def sel(n):return max([q for q in z.namelist()if q.startswith(raw) and q.endswith('/file%d.csv'%n)],key=lambda q:z.getinfo(q).file_size)
@functools.lru_cache(None)
def read(n):
 b=z.read(sel(n)); s=next(csv.reader([b.splitlines()[2].decode()]))
 return dt.strptime(s[1]+' '+s[3],'%Y/%m/%d %H:%M:%S'),np.loadtxt(io.BytesIO(b),delimiter=',',skiprows=27,usecols=(1,2,3)).T
def peaks(y,thr):
 dy=np.diff(y);hits=[]
 for k in np.argsort(dy)[::-1]:
  if dy[k]<thr: break
  if 0<k<len(dy)-1 and dy[k-1]<dy[k]>dy[k+1] and all(abs(k-j)>=20 for j in hits): hits.append(k)
 return np.array(sorted(hits),dtype=int)
@functools.lru_cache(None)
def window(n):
 t,*sig=read(n)[1]; t=t/1000
 return t,sig,[np.where(t>0)[0][peaks(y[t>0],th)]for y,th in zip(sig,(1e-9,2e-11))]
st=list(standards(z))
def early():
 t,*sig=read(232)[1];t=t/1000
 mask=(t>1200)&(t<5000)
 v=np.arange(9,2,-1)/3
 for y,thr,x in zip(sig,[2e-9,1e-11],[v*.06,(4-v)*.002*.96]):
  k=np.flatnonzero(mask)[peaks(y[mask],thr)]
  yield np.polyfit(x,[net(t,y,j,45) for j in k],1)
ea=list(early())
def calc(n,ts,bef,cal,upper=1800):
 t,sig,ks=window(n)
 off=(ts-read(n)[0]).total_seconds()
 jj=[ks1[(t[ks1]-off>bef)&(t[ks1]-off<upper)] for ks1 in ks]
 times=[t[k]-off for k in jj]
 if len(jj[0])!=len(jj[1]) or not len(jj[0]) or max(abs(times[0]-times[1]))>30:return [],[k.tolist() for k in times]
 h,d=[(np.array([net(t,y,i) for i in k])-b)/m for y,k,(m,b)in zip(sig,jj,cal)]
 return (2*h/d+1)/9,times[0].round(1).tolist()
remaining={s:v for s,v in ledger.items() if (v['核对方式']=='仅仓库分离系数表' or v['核对方式']=='初筛JSON' and ('/11 ' not in v['对应记录'] or s=='Mg-Mg'))}
assert len(remaining)==218
old168={s for s,v in remaining.items()if v['核对方式']=='仅仓库分离系数表'}
from collections import Counter,defaultdict
def nb(k):return json.loads(z.read(raw+k))['cells']
def src(nb):return ''.join(nb['source'])
from datetime import timedelta
jn={n[len(raw)+8:-6]:json.loads(z.read(n))['cells']for n in z.namelist()if n.startswith(raw+'12/mass/')and n.endswith('ipynb')}
def disp(c):return [''.join(o.get('text',o.get('data',{}).get('text/plain',[])))for o in c.get('outputs',[])if 'image/png' not in o.get('data',{})]

# Time, folder label and duration read from the historical January galvanostatic files.
events=[(dt.fromisoformat('2025-01-'+t),n,d)for t,n,d in [['07 10:50:10','Pt',1800],['07 11:49:57','Cu-Mn',1800],['07 13:50:58','Ni-Mn',1800],['07 15:25:04','Co-Mn',1800],['07 19:49:29','Fe-Mn',1800],['07 21:27:58','Mo-Mn',1800],['07 22:18:40','Ag-Mn',1800],['08 09:47:06','Pt',1650],['08 10:28:20','Pt-自制',1650],['08 11:12:26','Ag-W',1650],['08 13:03:55','Fe-W',1650],['08 14:34:19','Cu-W',1650],['08 15:38:26','Co-W',1650],['08 16:36:41','Ni-W',1650],['08 17:51:28','Mo-W',1650],['09 10:49:56','Pt',1650],['09 11:27:37','Co-Mo',1650],['09 13:12:10','Cu-Mo',1650],['09 14:24:34','Ni-Mo',1650],['09 15:25:06','Ag-Mo',1650],['09 16:16:57','Fe-Mo',1650],['09 17:08:33','Mo-Mo',1650],['09 17:59:20','Ag-Fe',1650],['09 19:10:19','Ni-Fe',1650],['09 20:04:18','Co-Fe',1650],['09 21:00:38','Mo-Fe',1650],['10 09:05:51','Pt',1650],['10 10:40:25','Pt',1650],['10 11:15:35','Co-Mo-重复',1650],['10 11:36:28','Ag-Co',500],['10 11:48:47','Cu-Fe',1650],['10 12:42:42','Fe-Fe',1600],['10 13:46:08','Fe-Co',1600],['10 14:57:24','Cu-Co',1600],['10 15:46:40','Mo-Co',1600],['10 15:53:52','Ag-Ni',900],['10 16:37:15','Ni-Co',1600],['10 17:32:18','Ag-Co',1600],['10 18:24:35','Co-Co',1600],['10 19:25:49','Ag-Ni',1600],['10 20:21:29','Co-Ni',1600],['10 21:14:07','Fe-Ni',1600],['11 09:57:16','Pt',1600],['11 10:25:49','Pt',1600],['11 10:28:31','Pt',1600],['11 11:00:01','Pt',1600],['11 11:01:06','Pt',1600],['11 11:27:06','Cu-Ni',1600],['11 11:27:26','Pt',1600],['11 11:56:14','Ni-Ni',1600],['11 13:50:33','Co-Cu',1600],['11 14:20:18','Fe-Cu',1600],['11 14:57:36','Mo-Cu',1600],['11 15:25:26','Ni-Cu',1600],['11 15:55:02','Cu-Cu',1600],['11 16:23:39','Co-Ag',1600],['11 16:55:26','Fe-Ag',1600],['11 17:24:17','Mo-Ag',1600],['11 17:56:23','Ni-Ag',1600],['11 20:08:47','Cu-Ag',1600],['11 20:36:43','Ag-Ag',1600],['11 21:06:57','Co-La',1600],['11 21:36:47','Fe-La',1600],['11 22:07:39','Cu-La',1600],['11 22:37:06','Ni-La',1600],['13 09:24:40','Pt',1600],['13 10:03:37','Pt',1600],['13 10:20:11','Ag-La',1200],['13 10:32:51','Ag-La',1600],['13 11:01:37','Co-La',1600],['13 11:23:06','Ag-Ce',1200],['13 11:34:19','Fe-Ce',1600],['13 12:50:45','Cu-Ce',1600],['13 13:18:36','Mo-Ce',1600],['13 14:44:13','Ag-Ce',1600],['13 15:12:26','Mo-La',1600],['13 15:49:42','Ni-Ce',1600],['13 16:25:14','Co-Cd',1600],['13 16:54:51','Ni-Cd',1600],['13 17:28:09','Ag-Cd',1600],['13 17:55:04','Mo-Cd',1600],['13 19:51:33','Cu-Cd',1600],['13 20:20:50','Fe-Cd',1600],['13 21:16:54','Co-Y',1600],['13 21:51:21','Co-Cd',1600],['13 22:25:52','Fe-Y',1600],['14 09:48:44','Pt',1600],['14 10:25:13','Pt',1600],['14 10:54:10','Ag-Y',1600],['14 11:24:16','Mo-Y',1600],['14 12:02:21','Ni-Y',1600],['14 15:16:49','Mo-In',1600],['14 15:45:30','Ag-In',1600],['14 16:18:43','Co-In',1600],['14 16:58:21','Ni-In',1600],['14 17:26:17','Fe-In',1600],['14 19:20:23','Cu-In',1600],['14 20:08:50','Co-Ga',1600],['14 20:38:46','Ni-Ga',1600],['14 21:11:15','Fe-Ga',1600],['14 21:40:34','Cu-Ga',1600],['15 10:17:48','Pt',1600],['15 10:48:13','Mo-Ga',1600],['15 11:57:19','Ag-Ga',1600],['15 13:20:12','Mo-Cr',1600],['15 15:02:28','Ag-Cr',1600],['15 19:29:58','Co-Cr',1600],['15 21:00:29','Ni-Cr',1600],['16 10:53:18','Pt',1600],['16 11:30:31','Pt',1600],['16 13:19:15','Cu-Cr',1600],['16 14:39:22','Mo-Sc',1600],['16 15:09:42','Ag-Sc',1600],['16 15:45:36','Co-Sc',1600],['16 16:13:33','Ni-Sc',1600],['16 16:47:17','Fe-Sc',1600],['16 17:15:32','Cu-Sc',1600],['16 17:42:36','Mo-Al',1600],['16 19:33:27','Ag-Al',1600],['16 20:01:20','Co-Al',1600],['16 20:30:05','Ni-Al',1600],['16 20:57:47','Fe-Al',1600],['16 21:26:52','Cu-Al',1600],['16 22:00:45','Fe-Cr',1600],['20 11:24:22','Pt',1600],['20 11:52:53','Pt',1600],['20 12:50:47','Mo-Zn',1600],['20 13:20:02','Ag-Zn',1600],['20 13:50:38','Co-Zn',1600],['20 14:26:28','Ni-Zn',1600],['20 14:55:38','Fe-Zn',1600],['20 15:23:09','Cu-Zn',1600],['20 15:54:08','Mo-Mg',1600],['20 16:22:35','Ag-Mg',1600],['20 16:53:58','Co-Mg',1600],['20 17:24:52','Ni-Mg',1600],['20 18:29:58','Fe-Mg',1600],['20 19:03:21','Cu-Mg',1600],['20 19:31:17','Mo-Pb',1600],['20 20:07:15','Ag-Pb',1600],['20 20:44:20','Co-Pb',1600],['20 21:14:04','Ni-Pb',1600],['20 21:49:18','Fe-Pb',1600],['20 22:18:31','Cu-Pb',1600],['21 08:52:59','Pt',1600],['21 09:24:46','Pt',1600],['21 09:52:39','Mo-V',1600],['21 10:20:09','Ag-V',1600],['21 10:48:45','Co-V',1600],['21 12:34:51','Ni-V',1600],['21 13:02:47','Fe-V',1600],['21 13:31:33','Cu-V',1600],['21 14:25:17','Mo-Au',1600],['21 14:53:01','Ag-Au',1600],['21 15:20:59','Co-Au',1600],['21 15:49:03','Ni-Au',1600],['21 16:16:24','Fe-Au',1600],['21 17:12:07','Mo-Pt',1600],['21 17:39:40','Cu-Au',1600],['21 18:11:28','Ag-Pt',1600],['21 18:38:27','Co-Pt',1600],['21 19:05:35','Ni-Pt',1600],['21 19:33:53','Fe-Pt',1600],['21 20:01:14','Cu-Pt',1600],['21 20:29:02','Mo-Pd',1600],['21 20:57:01','Ag-Pd',1600],['21 21:24:38','Co-Pd',1600],['21 21:52:19','Ni-Pd',1600],['21 22:21:26','Fe-Pd',1600],['21 22:58:51','Cu-Pd',1600],['22 08:55:22','Pt',1600],['22 09:23:23','Pt',1600],['22 09:55:25','Mo-Ru',1600],['22 10:22:50','Ag-Ru',1600],['22 10:50:47','Co-Ru',1600],['22 11:18:42','Ni-Ru',1600],['22 11:46:24','Fe-Ru',1600],['22 12:14:24','Cu-Ru',1600],['22 12:42:08','Mo-Ca',1600],['22 13:09:52','Ag-Ca',1600],['22 13:37:44','Co-Ca',1600],['22 14:09:13','Ni-Ca',1600],['22 14:36:56','Fe-Ca',1600],['22 15:04:11','Cu-Ca',1600],['22 15:32:08','Mo-Ba',1600],['22 15:59:33','Ag-Ba',1600],['22 16:27:07','Co-Ba',1600],['22 16:54:38','Ni-Ba',1600],['22 17:22:57','Fe-Ba',1600],['22 17:50:21','Cu-Ba',1600],['22 19:14:36','Mo-Sr',1600],['22 19:59:15','Ag-Sr',1600],['22 20:46:16','Co-Sr',1600],['22 21:13:58','Ni-Sr',1600],['22 21:41:46','Fe-Sr',1600],['22 22:09:41','Cu-Sr',1600]]]

from scipy.signal import find_peaks
def rawj(n):
 if n==204:return read(204)
 start,a=read(n)
 if n==206:
  dat=z.read(raw+'12/mass/file206.dat')
  buf=np.ndarray(((len(dat)-5)//184,4,2),dtype='<f8',buffer=dat,offset=31,strides=(184,46,12))
  b=np.column_stack([buf[1:,0,0],buf[1:,:2,1]]).T
  assert np.allclose(a,b[:,:a.shape[1]],atol=1e-20,rtol=1e-8)
  a=b
 return start,a
def saved(cc):
 s=next(disp(c)[0] for c in cc if '/9' in src(c) and 'reshape' in src(c)and disp(c))
 return np.array([[float(v)for v in a.split(',')]for a in re.findall(r'\[([ 0-9.\-+,e\n]+)\]',s)])
def params(cc):
 return np.array([[float(u)for u in l.split(', ')[1:]]for c in cc for text in disp(c)for l in text.splitlines()if l.startswith('fitted line')])
def get(cs,a,off):
 sec=a[0]/1000
 rg=[l for c in cs for l in src(c).splitlines()if l.startswith('interested_range =')][off]
 ths=[float(l)for c in cs for l in re.findall(r'find_peaks\(x, distance = 20, height = ([.e0-9-]+)',src(c))][2*off:2*off+2]
 pairs=re.findall(r'time_line_raw>(\d+)[^<>]*time_line_raw<(\d+)',rg)
 mask=np.logical_or.reduce([(sec>int(l))&(sec<int(h))for l,h in pairs])
 t=sec[mask];ys=a[1:,mask];ids=[find_peaks(np.diff(y),distance=20,height=th)[0]for y,th in zip(ys,ths)]
 return t,ids,[np.array([net(t,y,i,45 if off else 40)for i in ix])for y,ix in zip(ys,ids)]
def evaluate(nm,cs):
 num=int(re.findall(r'\d+',nm)[0])
 start,a=rawj(num)
 tc,ic,vals=get(cs,a,0)
 v=np.arange(9,2,-1)/3
 levels=np.tile(v,src(next(c for c in cs if 'x = np.concatenate' in src(c))).count('H2_volume')) if num!=194 else np.r_[v[::2],v]
 fits=np.array([np.polyfit(x,l,1)[::-1] for x,l in zip((levels*.12,(4-levels)*.005*.96),vals)]) if all(len(l)==len(levels) for l in vals)else None
 if num==201:start,a=rawj(204)
 t,ix,signal=get(cs,a,1)
 if nm=='file206-2':
  signal=[v[:78]for v in signal];ix=[v[:78]for v in ix]
 if not all(len(v)==len(signal[0]) and len(v)%3==0 for v in signal):return None,[len(l)for l in signal]
 calc=fiterr=None
 if fits is not None:
  fiterr=np.max(abs(fits/params(cs)-1))
 else:fits=params(cs)
 h,d=[(v-b)/m for v,(b,m) in zip(signal,fits)]
 calc=((2*h/d+1)/9).reshape(-1,3)
 save=saved(cs)
 err=np.max(abs(calc-save))if len(calc) and calc.shape==save.shape else None
 return [start,t[ix[0]].reshape(-1,3),calc,save,fiterr,err],[len(k)for k in ic]
def near(tt):
 return min([(int((tt-e).total_seconds()),s,i)for i,(e,s,d) in enumerate(events)],key=lambda q:abs(q[0]))
def allm():
 for n,c in sorted(jn.items()):
  try:r,ns=evaluate(n,c)
  except ValueError:continue
  if not r or r[-1] is None or r[-1]>1e-6:continue
  start,t,calc,save,fiterr,err=r
  for rank,(ti,row)in enumerate(zip(t,calc)):
   tt=start+timedelta(seconds=float(ti[0]))
   lag,s,ix=near(tt)
   yield n,rank,tt,lag,s,ix,row,targets.get(s)

def checknight(nm,n,lo,hi):
 cs=jn[nm];s,a=rawj(n)
 t=a[0]/1000
 fk=(t>lo)&(t<hi)
 tw=t[fk]
 sig=a[1:,fk]
 ths=[float(l)for c in cs for l in re.findall(r'find_peaks\(x, distance = 20, height = ([.e0-9-]+)',src(c))][2:4]
 ii=[find_peaks(np.diff(y),distance=20,height=th)[0]for y,th in zip(sig,ths)]
 h,d=[(np.array([net(tw,y,i)for i in k])-b)/m for y,k,(b,m) in zip(sig,ii,params(cs))]
 val=(2*h/d+1)/9
 w=saved(cs).ravel()
 print(nm,len(val),len(w),np.round(val[:3],5),w[:3], 'full prefix',np.flatnonzero(abs(val[:min(len(val),len(w))]-w[:min(len(val),len(w))])>1e-6)[:6])
 return tw[ii[0]],val

def timed():
 used=defaultdict(list);miss=[]
 for n,rank,tt,lag,s,ix,row,target in allm():
  if (rank==0):
   r,_=evaluate(n,jn[n])
   assert r[-1]<1e-7 and r[-2]<1e-6
  candidates=[(s,int((tt-t).total_seconds()),d) for t,s,d in events if 60<=(tt-t).total_seconds()<=650 and d>=1200]
  if len(candidates)!=1:miss.append((n,rank+1,str(tt)[5:16],round(row[1:].mean(),3),candidates));continue
  sm,l,d=candidates[0]
  if sm not in old168:continue
  used[sm].append((n,rank+1,str(tt)[5:16],l,np.round(row,5).tolist(),float(row[1:].mean())))
 return used,miss

def fit191():
 t,a=rawj(191)
 ts,ic,vs=get(jn['file191'],a,0)
 sig=a[1:,(a[0]/1000>6450)&(a[0]/1000<10400)]
 v=np.arange(9,2,-1)/3
 def standard(y,k):
  edges=np.flatnonzero((ts>ts[k]-40)&(ts<ts[k]+280))[[0,-1]]
  ix=(ts>ts[k]+55)&(ts<ts[k]+100)
  return np.mean(y[ix]-np.interp(ts[ix],ts[edges],y[edges]))
 pp=np.array([np.polyfit(l,[standard(y,k)for k in kx],1)[::-1]for y,kx,l in zip(sig,ic,(v*.12,(4-v)*.005*.96))])
 print('fit 191 relative error',np.max(abs(pp/params(jn['file191'])-1)))
 assert np.allclose(pp/params(jn['file191']),1,atol=1e-6)
 tt,vs=checknight('file191',191,10400,49000)
 return [(near(t+timedelta(seconds=float(k)))[1],v)for k,v in zip(tt[::3],vs.reshape(-1,3))][1:]
def chdat(k):
 dat=z.read(raw+k)
 buf=np.ndarray(((len(dat)-5)//184,4,2),dtype='<f8',buffer=dat,offset=31,strides=(184,46,12))
 return np.column_stack([buf[1:,0,0],buf[1:,:2,1]]).T
s231=dt(2025,4,21,16,42,56)
s260=dt(2025,5,25,19,40,23)
a231=chdat('1/file231.dat')
a260=chdat('2/file260.dat')
def cals(a,wlo,whi,lower=40):
 t=a[0]/1000;m=(t>wlo)&(t<whi);t=t[m]
 v=np.arange(9,2,-1)/3
 ii=[find_peaks(np.diff(y[m]),distance=20,height=th)[0]for y,th in zip(a[1:],(2e-9,1e-11))]
 assert list(map(len,ii))==[7,7],list(map(len,ii))
 return [np.polyfit(x,[net(t,y[m],k,lower)for k in ids],1)for y,ids,x in zip(a[1:],ii,[v*.06,(4-v)*.002*.96])]
cf231=cals(a231,800,5000)
def apr():
 for bn in range(4):
  j=json.loads(z.read(next(k for k in z.namelist()if k.startswith(raw+str(bn)+'/')and k.endswith('.json'))))
  for i in j['substance1']:
   sm=j['substance1'][i]+'-'+j['substance2'][i]
   if sm not in remaining:continue
   ts=dt.strptime(j['mass_time_start'][i],'%Y/%m/%d %H:%M:%S')
   num=231 if ts<s231+timedelta(days=5)else 232 if ts<s260 else 260
   t0,a,par={231:(s231,a231,cf231),232:(read(232)[0],read(232)[1],st),260:(s260,a260,st)}[num]
   t=a[0]/1000;off=(ts-t0).total_seconds()
   ks=[find_peaks(np.diff(y),distance=20,height=th)[0]for y,th in zip(a[1:],(1e-9,2e-11))]
   def take(k):return k[(t[k]-off>0)&(t[k]-off<1900)]
   ks=list(map(take,ks))
   yield bn,num,sm,j,i,t,off,ks,a,par
def results(t,ks,a,par):
 h,d=[(np.array([net(t,y,k)for k in ix])-b)/m for y,ix,(m,b)in zip(a[1:],ks,par)]
 return (2*h/d+1)/9

ec231=cals(a231,800,6000,45)
def testap():
 for bn,num,s,j,i,t,off,ks,a,par in apr():
  assert all(len(x)==3 for x in ks)
  if s not in ('Ce-Nb','Ce-Mo'):par=ec231 if num==231 else ea
  vs=results(t,ks,a,par)
  yield s,num,vs

def pure():
 cs=nb('11/mass/file416.ipynb')
 tc,ix,vv=get(cs,read(397)[1],0)
 v=np.arange(9,2,-1)/3
 coef=[np.polyfit(x,yy,1)for x,yy in zip((v*.08,(4-v)*.002*.96),vv)]
 assert np.max(abs(np.array(coef)[:,::-1]/params(cs)-1))<1e-7
 js=json.loads(z.read(raw+'11/initial_sampling.json'))
 for i,x in js['substance1'].items():
  sm=x+'-'+x
  if sm not in targets or '/11 'not in ledger[sm]['对应记录']:continue
  ts=dt.strptime(js['mass_time_start'][i],'%Y/%m/%d %H:%M:%S')
  ys,tt=calc(416,ts,0,coef,1450)
  yield sm,ys,tt

late={s:r for s,r in ledger.items()if s not in idx and r['对应记录'].startswith('file')}
def latecalc(s,r):
 label=r['对应记录']
 n=int(re.search(r'file(\d+)',label)[1])
 ts=dt.fromisoformat(re.search(r'2025-\d+-\d+ \d+:\d+:\d+',label)[0])
 cal=ea if n in (233,234,235,236)and r['核对方式']=='早期标定窗口复现'else st
 return n,ts,calc(n,ts,0,cal,1750)

records={}
mixed=json.loads((base/'calibration_0121.json').read_text(encoding='utf8'))['records']
assert len(mixed)==24 and {s for s,r in mixed.items() if r['calibration']=='file206-1.ipynb'}=={'Co-Pd','Cu-Pd'}
assert all(r['calibration'] in ('file206.ipynb','file206-1.ipynb') for r in mixed.values())
precise={}

def put(sm,source,method,values,use,cal,alt=None):
 assert sm in targets and sm not in records,sm
 chosen=np.array(values)[list(use)]
 assert len(chosen)>0 and np.isfinite(chosen).all()
 x=float(chosen.mean())
 assert (alt is not None)==(sm in mixed)
 chosen_cal=cal
 selected=x
 if sm in mixed:
  assigned=mixed[sm]
  chosen_cal=assigned['calibration']
  assert source.startswith('file206 group '+str(assigned['group'])+' (01-21 ')
  selected=x if chosen_cal=='file206-1.ipynb' else float(alt)
 assert selected>0 and np.isfinite(selected)
 precise[sm]=(selected,chosen_cal)
 records[sm]=[sm,selected,source,method,chosen_cal,'','+'.join(str(i+1) for i in use),selected]
def check_jan():
 a,miss=timed()
 assert len(a)==153
 m={s:(q[0][0],q[0][1])for s,q in a.items()if len(q)==1}
 assert len(m)==151
 # The separate 9 January notebook used a 55 s rather than 50 s start for standards.
 for i,(sm,row) in enumerate(fit191(),start=2):
  put(sm,'file191 group '+str(i),'Et timing, last two groups extended to full scan',row,[1,2],'file191')
 # Link mass spectra to the immediately following voltammetry scans.
 lsv_groups={'Cu-Ni':('file194',14),'Mo-Ni':('file195',3),'Ag-Cu':('file195',5),'Co-Ce':('file197',4),'Cu-Y':('file197',18),'Co-La':('file195',17),'Co-Cd':('file197',11)}
 assert not set(m)&set(lsv_groups)
 m.update(lsv_groups)
 assert len(set(m.values()))==len(m)==158
 _,ix,yy=get(jn['file206-1'],rawj(206)[1],1)
 h,d=[(y-b)/k for (b,k),y in zip(params(jn['file206']),yy)]
 prev=((2*h/d+1)/9).reshape(-1,3)[:,1:].mean(axis=1)
 fits={name:evaluate(name,jn[name])[0]for name,_ in sorted(set((n,0)for n,i in m.values()))}
 for s,(name,i)in m.items():
  when,t,vals,nbval,fiterr,residual=fits[name]
  assert fiterr<1e-6 and residual<1e-7
  tt=when+timedelta(seconds=float(t[i-1,0]))
  srcfile='file204'if name=='file201'else name.replace(' ','').split('-')[0]
  path=f'{srcfile} group {i} ({tt:%m-%d %H:%M:%S})'
  put(s,path,'LSV timing' if s in lsv_groups else 'Et timing',vals[i-1],[1,2],name,prev[i-1] if name=='file206-1'else None)
 assert set(records)==old168
 assert round(float(records['Ag-Mn'][7]),1)==6.8 and round(float(records['Mo-Mn'][7]),1)==5.2
def others():
 check(z,None)
 for sm,r in idx.items():
  # check() above independently validates each archived row before use.
  ms,*signals=read_signal(z,r['record'])
  h2,hd=[(np.array([net(ms/1000,y,int(r[f'mz{mass}_row_{i}'])-28)for i in (1,2,3)])-b)/m
         for mass,y,(m,b) in zip((2,3),signals,st)]
  vals=(2*h2/hd+1)/9
  np.testing.assert_allclose(vals,[float(r['coefficient_'+str(i)])for i in (1,2,3)],rtol=1e-9,atol=0)
  put(sm,r['record'],'indexed injections',vals,[int(i)-1 for i in r['injections_used'].split('+')],'file232')
 for sm,n,vs in testap():
  put(sm,'file'+str(n),'JSON times',vs,[1,2],('file231' if n==231 else 'file232')+('' if sm in ('Ce-Nb','Ce-Mo')else ' inferred early window'))
 for sm,vs,tt in pure():
  assert len(vs)==(2 if sm=='Mg-Mg'else 3)
  put(sm,'file416','visible injection' if sm=='Mg-Mg'else 'JSON times',vs,[1]if sm=='Mg-Mg' else [1,2],'file397')
 for sm,r in late.items():
  n,ts,(vs,t)=latecalc(sm,r)
  assert len(vs)>=2
  single=r['核对方式']=='单针吻合'
  put(sm,'file'+str(n)+' '+str(ts),'last visible injection' if single else 'time match',vs,[len(vs)-1] if single else [len(vs)-2,len(vs)-1],'file232 inferred early window' if r['核对方式']=='早期标定窗口复现'else 'file232')
check_jan()
others()
assert set(records)==set(targets)

z.close()
assert set(precise)==set(targets)

assert len(precise)==561
if args.targets:
 ref=readtargets(args.targets)
 assert len(ref) in (561,673) and set(records)<=set(ref)
 largest=max((abs(ref[k]-precise[k][0]),k) for k in records)
 print('Max absolute difference:',largest)
 assert largest[0]<1e-8
with args.out.open('x',encoding='utf-8',newline='')as f:
 w=csv.writer(f,lineterminator='\n')
 w.writerow(['sample','separation_coefficient','record','source_match','calibration','used_position'])
 for k in sorted(records):
  row=records[k]
  w.writerow(row[:5]+[row[6]])
print('Wrote',len(records),'screening records to',args.out)
