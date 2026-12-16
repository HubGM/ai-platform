"""Estimate apparent size changes of matched details, without assuming camera motion."""
import json
import sys
import cv2
import numpy as np

cv2.setNumThreads(2)
def measure(frames):
    detector=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.02)
    points=[detector.detectAndCompute(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),None) for x in frames]
    matcher=cv2.BFMatcher()
    estimates=[]
    for (ka,da),(kb,db) in zip(points,points[1:]):
        if da is None or db is None or len(db)<2:
            return None
        pairs=[m for m,n in matcher.knnMatch(da,db,k=2) if m.distance<.72*n.distance]
        if len(pairs)<20:
            return None
        a=np.float32([ka[m.queryIdx].pt for m in pairs])
        b=np.float32([kb[m.trainIdx].pt for m in pairs])
        transform,keep=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2.5)
        if transform is None or keep.sum()<18 or keep.mean()<.40:
            return None
        inliers=a[keep.ravel().astype(bool)]
        coverage=cv2.contourArea(cv2.convexHull(inliers))/np.prod(frames.shape[1:3])
        if coverage<.035:
            return None
        estimates.append(dict(scale=round(float(np.linalg.norm(transform[0,:2])),5),
                              inliers=int(keep.sum()),area=round(float(coverage),3)))
    return dict(ratio=round(float(np.prod([x['scale'] for x in estimates])),4),steps=estimates)

if __name__=='__main__':
    frames=np.frombuffer(sys.stdin.buffer.read(),np.uint8).reshape(-1,5,320,560,3)
    print(json.dumps([measure(group) for group in frames]))
