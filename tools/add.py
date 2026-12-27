#!/usr/bin/env python3
"""Добавить работу на сайт. Запуск из корня репозитория:
  python3 tools/add.py --cat info --place start фото.jpg
  python3 tools/add.py --cat retouch --place 3 --mode two до.jpg после.jpg
--mode: one (картинка), h (склейка до|после), H (после|до), v (до сверху), V (после сверху), two (два файла), video (ролик + кадр заставки jpg)
--place: start, end или номер места. --cover: поставить на обложку раздела.
Печатает качество совмещения; число inliers меньше 15 значит, что кадры не совпали: используй --mode one."""
import argparse,json,os,shutil,time
import cv2,numpy as np
from PIL import Image,ImageOps,ImageCms
import io
def load(f):
    im=ImageOps.exif_transpose(Image.open(f));icc=im.info.get('icc_profile')
    if im.mode in('RGBA','LA','P'):
        im=im.convert('RGBA');b=Image.new('RGB',im.size,'white');b.paste(im,mask=im.split()[3]);im=b
    elif icc:
        try:im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(icc)),ImageCms.createProfile('sRGB'),outputMode='RGB')
        except Exception:pass
    return np.array(im.convert('RGB'))
def split(a):
    n=a.shape[1];d=np.abs(np.diff(a.astype(np.int16),axis=1)).mean(2);e=np.median(d,0)+d.mean(0)*.5
    lo,hi=int(n*.47),int(n*.53);c=lo+int(e[lo:hi].argmax());return c+1 if e[c]>2.2*np.median(e[lo:hi])+1 else n//2
def align(A,B):
    s=min(1,1600/max(B.shape[:2]));g=[cv2.createCLAHE(3).apply(cv2.cvtColor(cv2.resize(z,None,fx=s,fy=s,interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)) for z in(A,B)]
    sf=cv2.SIFT_create(4000);(ka,da),(kb,db)=[sf.detectAndCompute(z,None) for z in g];inl=0;M=None
    if da is not None and db is not None and min(len(ka),len(kb))>10:
        m=[p[0] for p in cv2.BFMatcher().knnMatch(da,db,k=2) if len(p)==2 and p[0].distance<.75*p[1].distance]
        if len(m)>=12:
            M,I=cv2.estimateAffinePartial2D(np.float32([ka[q.queryIdx].pt for q in m]),np.float32([kb[q.trainIdx].pt for q in m]),ransacReprojThreshold=3);inl=int(I.sum()) if M is not None else 0
    h,w=B.shape[:2]
    if M is not None and inl>=15:
        M[:,2]/=s;sc=np.hypot(M[0,0],M[1,0]);rot=np.degrees(np.arctan2(M[1,0],M[0,0]))
        if .8<sc<1.25 and abs(rot)<6:
            if abs(sc-1)<.0025 and abs(rot)<.12:M=np.float32([[1,0,round(M[0,2]+(M[0,0]-1)*w/2)],[0,1,round(M[1,2]+(M[1,1]-1)*h/2)]])
            W=cv2.warpAffine(A,M,(w,h),flags=cv2.INTER_CUBIC);K=cv2.warpAffine(np.full(A.shape[:2],255,np.uint8),M,(w,h));x0,y0,x1,y1=0,0,w,h
            while True:
                r=K[y0:y1,x0:x1];e=[(r[:,0]<250).mean(),(r[:,-1]<250).mean(),(r[0]<250).mean(),(r[-1]<250).mean()];j=int(np.argmax(e))
                if e[j]<.002:break
                x0+=j==0;x1-=j==1;y0+=j==2;y1-=j==3
            print(f'inliers {inl}, масштаб {sc:.3f}, поворот {rot:.2f}, осталось кадра {(x1-x0)*(y1-y0)/(w*h):.0%}');return W[y0:y1,x0:x1],B[y0:y1,x0:x1]
    print(f'inliers {inl}: кадры не совместились');hh,ww=min(A.shape[0],h),min(A.shape[1],w)
    return [z[(z.shape[0]-hh)//2:][:hh,(z.shape[1]-ww)//2:][:,:ww] for z in(A,B)]
def main():
    p=argparse.ArgumentParser();p.add_argument('--cat',required=True);p.add_argument('--place',default='start');p.add_argument('--mode',default='one');p.add_argument('--cover',action='store_true');p.add_argument('files',nargs='+');a=p.parse_args()
    s=json.load(open('site.json'));c=next(c for c in s['cats'] if c['k']==a.cat);id='c'+format(int(time.time()*1000),'x');v=None;typ='image'
    if a.mode=='video':
        v='video/'+id+os.path.splitext(a.files[0])[1].lower();os.makedirs('video',exist_ok=True);assert os.path.getsize(a.files[0])<50<<20,'видео больше 50 МБ';shutil.copy(a.files[0],v);im=load(a.files[1]);typ='video'
    elif a.mode=='one':im=load(a.files[0])
    else:
        if a.mode=='two':
            A,B=map(load,a.files[:2])
            if abs((A.shape[1]/A.shape[0])/(B.shape[1]/B.shape[0])-1)<.02 and A.shape!=B.shape:A=cv2.resize(A,B.shape[1::-1],interpolation=cv2.INTER_AREA)
        else:
            x=load(a.files[0]);x=x.transpose(1,0,2) if a.mode in'vV' else x;k=split(x);A,B=x[2:-2,3:k-3],x[2:-2,k+3:-3]
            if a.mode in'vV':A,B=A.transpose(1,0,2),B.transpose(1,0,2)
            A,B=A.copy(),B.copy()
            if a.mode.isupper():A,B=B,A
        A,B=align(A,B);k=min(1,2048/max(B.shape[:2]));z=(round(B.shape[1]*k),round(B.shape[0]*k));im=np.hstack([np.array(Image.fromarray(q).resize(z,Image.LANCZOS)) for q in(A,B)]);typ='pair'
    I=Image.fromarray(im);n=2 if typ=='pair' else 1
    if n==1:I.thumbnail((2560,2560),Image.LANCZOS)
    w,h=I.width//n,I.height;I.save(f'full/{id}.webp',quality=94,method=5);r=min(1,700/h,900/w)
    (I.resize((round(w*r)*n,round(h*r)),Image.LANCZOS) if r<1 else I).save(f'thumb/{id}.webp',quality=82,method=5)
    it=dict(id=id,cat=a.cat,type=typ,w=w,h=h)
    if v:it['video']=v
    m=[x for x in s['works'] if x['cat']==a.cat];o=[x for x in s['works'] if x['cat']!=a.cat];i=0 if a.place=='start' else len(m) if a.place=='end' else int(a.place)-1;m.insert(i,it)
    f=next((j for j,x in enumerate(s['works']) if x['cat']==a.cat),len(s['works']));b=sum(x['cat']!=a.cat for x in s['works'][:f]);s['works']=o[:b]+m+o[b:]
    if a.cover:c['cover']=([*c['cover'],id])[-3:] if len(c['cover'])==3 else [id]
    j=lambda x:json.dumps(x,ensure_ascii=False,separators=(',',':'));open('site.json','w').write('{"cats":[\n'+',\n'.join(map(j,s['cats']))+'\n],"works":[\n'+',\n'.join(map(j,s['works']))+'\n]}\n');print('добавлено',it)
if __name__=='__main__':main()
