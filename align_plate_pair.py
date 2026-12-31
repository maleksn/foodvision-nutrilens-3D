import cv2,numpy as np
from pathlib import Path
cache=Path.home()/'nutri-run'/'pair'
out=Path('results/plate_pair')
out.mkdir(exist_ok=True,parents=True)
def outline(name):
    im=cv2.imread(name+'_plate.jpg',0)
    im=cv2.resize(im,(960,1280),interpolation=cv2.INTER_AREA)
    b=cv2.threshold(cv2.GaussianBlur(im,(9,9),0),147,255,cv2.THRESH_BINARY)[1]
    b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    c=max(cv2.findContours(b,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
    (x,y),(w,h),_=cv2.fitEllipse(c)
    r=(w+h)/4
    # Refine with a robust fit of the strongest light-to-dark transitions near the rim.
    t=np.linspace(0,2*np.pi,720,endpoint=False)
    unit=np.stack([np.cos(t),np.sin(t)],axis=-1)
    smooth=cv2.GaussianBlur(im.astype(np.float32),(9,9),0)
    for _ in range(3):
        radii=np.arange(.84*r,1.12*r,1)
        xy=(np.array([x,y])+unit[:,None,:]*radii[None,:,None]).astype('float32')
        profiles=cv2.remap(smooth,xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR)
        drop=profiles[:,:-6]-profiles[:,6:]
        edge=xy[np.arange(len(t)),np.argmax(drop,axis=1)+3]
        ok=(drop.max(axis=1)>40)&(abs(np.linalg.norm(edge-[x,y],axis=1)-r)<(.14 if _==0 else .04)*r)
        (x,y),(w,h),_=cv2.fitEllipse(edge[ok])
        r=(w+h)/4
    c=np.rint(edge[ok]).astype('int32')
    region=cv2.drawContours(np.zeros_like(im),[c],-1,255,-1)
    detector=cv2.SIFT_create(contrastThreshold=.02)
    kp,d=detector.detectAndCompute(im,region)
    return np.array([x,y,r]),kp,d,region
def register():
    a,k1,d1,m1=outline('empty')
    b,k2,d2,m2=outline('full')
    good=[i for i,j in cv2.BFMatcher().knnMatch(d1,d2,k=2) if i.distance<.72*j.distance]
    p=np.float32([k1[i.queryIdx].pt for i in good])
    q=np.float32([k2[i.trainIdx].pt for i in good])
    M,ok=cv2.estimateAffinePartial2D(p,q,ransacReprojThreshold=4)
    err=np.linalg.norm(p@M[:,:2].T+M[:,2]-q,axis=1)[ok.ravel()>0]
    angle=np.arctan2(M[1,0],M[0,0])
    T=cv2.getRotationMatrix2D(tuple(a[:2]),-np.degrees(angle),b[2]/a[2])
    T[:,2]+=b[:2]-a[:2]
    w=cv2.warpAffine(m1,T,(960,1280))>127
    iou=(w&(m2>0)).sum()/(w|(m2>0)).sum()
    print(a,b,M,len(err),np.median(err),np.degrees(angle),iou)
    np.savez(cache/'alignment.npz',full=b,empty=a,T=T,iou=iou,angle=angle,inliers=len(err),median_err=np.median(err))
if __name__=='__main__':register()
