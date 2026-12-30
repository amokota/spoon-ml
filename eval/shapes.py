"""Turns 3D spoon models (.glb) into point clouds lying level, with their true volume from a flooding calculation.
The models are in Objaverse 1.0 under the names listed below.
python eval/shapes.py folder_with_glb practice|test shapes.npz"""
import glob, heapq, os, sys
import cv2, numpy as np, trimesh
from concurrent.futures import ProcessPoolExecutor
def flood(Z):   # water level of every cell when everything outside drops away
    h,w=Z.shape; L=np.full(Z.shape,np.inf); done=np.isnan(Z); q=[]
    out=np.pad(done,1,constant_values=True)
    edge=(~done)&(out[:-2,1:-1]|out[2:,1:-1]|out[1:-1,:-2]|out[1:-1,2:])
    for y,x in zip(*np.nonzero(edge)): L[y,x]=Z[y,x]; q.append((Z[y,x],y,x)); done[y,x]=True
    heapq.heapify(q)
    while q:
        l,y,x=heapq.heappop(q)
        for a,b in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
            if 0<=a<h and 0<=b<w and not done[a,b]: done[a,b]=True; L[a,b]=max(l,Z[a,b]); heapq.heappush(q,(L[a,b],a,b))
    return np.where(np.isfinite(L),L-Z,0)
def height(P,n=150,sign=1):
    lo=P[:,:2].min(0); s=(P[:,0].max()-lo[0])/n; g=((P[:,:2]-lo)/s).astype(int); W=g.max(0)+1; Z=np.full((W[1],W[0]),-np.inf); np.maximum.at(Z,(g[:,1],g[:,0]),P[:,2]*sign); m=np.isfinite(Z); f=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))>0; D=cv2.dilate(np.where(m,Z,-1e9),np.ones((3,3))); Z=np.where(m,Z,np.where(f&(D>-1e8),D,np.nan)); return Z,s
def basin(P,n=150):
    Z,s=height(P,n); d=np.nan_to_num(flood(Z)); k,lab,st,_=cv2.connectedComponentsWithStats((d>1e-9*1).astype(np.uint8)); 
    if k<2: return 0,None,Z,s,d
    v=[d[lab==i].sum() for i in range(1,k)]; i=int(np.argmax(v))+1; return v[i-1]*s*s,lab==i,Z,s,np.where(lab==i,d,0)
def rot(a,axis): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]]) if axis=='y' else np.array([[1,0,0],[0,c,-s],[0,s,c]])
def prepare(f,seed=0):
    try:
        m=trimesh.load(f,force='mesh',process=False); np.random.seed(seed); P=np.asarray(trimesh.sample.sample_surface(m,900000,seed=seed)[0]); P=P-P.mean(0); _,V=np.linalg.eigh(np.cov(P[::20].T)); P=P@V[:,[2,1,0]]; P/=np.ptp(P[:,0]); best=(0,None)
        S=P[::9]
        for up in (1,-1):
            for a in np.radians(np.arange(-24,25,6)):
                Q=S*[1,up,up]@rot(a,'y').T; v=basin(Q,90)[0]
                if v>best[0]: best=(v,(up,a))
        if not best[1]: return f,None
        up,a0=best[1]; b2=(0,None)
        for a in a0+np.radians([-4,-2,0,2,4]):
            for b in np.radians([-3,0,3]):
                v=basin(S*[1,up,up]@rot(a,'y').T@rot(b,'x').T,90)[0]
                if v>b2[0]: b2=(v,(a,b))
        Q=P*[1,up,up]@rot(b2[1][0],'y').T@rot(b2[1][1],'x').T; v,bm,Z,s,d=basin(Q,260); xs=np.nonzero(bm.any(0))[0]
        if xs.mean()<Z.shape[1]/2: Q=Q*[-1,-1,1]; v,bm,Z,s,d=basin(Q,260)
        return f,dict(P=Q.astype(np.float32),V=v,mask=bm,Z=Z,s=s,d=d,faces=len(m.faces))
    except Exception as e: return f,str(e)[:80]
PRACTICE = "9b3e16a7a2c04ca5907a09e4e4daaac7 f323dc9f6b804e8c9b6bfa9f781e4241 10e38281dfaa42b0860e2094cea63855 15e368152d2b4e469ab6d33732d31994 c35b1bd90e38489e878d922de5e212f0 8c68065ea53d4befb01ec305cc3646de 9e21771ced474b19a1420484c23ec0a5 75f279bbfc6e4d9aad23a0518d2d94b6 2d129adb316540849f03bb43d129a4ff 98c9fc6a50414f68979318c693fe25f8 96467926442342eab2c797de0ed80e6a 02c0dd0a4a9f4e7f9017d549bfe2e124 3826e5f1096f4bde840ae10a9e38c6e2 e2b2c437da8b40dfb32881352144bcc8 559196fd66eb403c8278590b8df49257 8ed15f3bd59f4805b3720e07c4155a7b 14d76cc31f824dce97295111161d4007 9043f465b9e34da5bb87fb45373cb5dd 77f3137d9cad45f48cbf44a8f93c0b6e f162cee189bc450cb0bf9df9984ea45b 6112888844dd4e1c8579f0c30059d0f6 54fe5d415ab745aa9428ed99d65ea537 4751dd9ed8654517bc66b4d7443ada82 8aea6a87c9d74d47ba2787f779a55561 7cb48c37e44342e2bfb56f8501c4497c 55ca8d1ed3e74bd399c92d91ee1e7da1 2671dc58bd2c4fcab8e5eab911a8a1fa 10aa014dafc34bb297ed72b2e171ad73 824ffd9227004b52bd99cf1239e666e5 1e5c21e32bdd447c8e89923a6e15ffb4 862ac9fcc4104b5fb828fd5b2c3136a7 e55af322cf8f43fa9b4fb2b368bafd0f 40d1e9d807fc41fc9b94c5511742071a 8a64f673619f4bc6a3bfcd51528b2c65 d7ab5d939cd8438aa09f3220eed398dd 29677102e1804e72bbb68b408890b77b 0b68dc92604f47c89065c8c21be8a8df 2613c5f24bb3407da2664c410c34d523 235d46c8a1fe449ab69c933f3cd2298b 1a3f94e7c1734d0f8c685be0b8adec8a e6823583dbca4d219ac303e96cd797fa a1ee69e7687543aa8753ad054481d67f afb4582e1f2a44589b418b54bd580cea d415ec55aec448f4941ebd3c6e2d35bd a89123ef6a014d7ea394a63fb8a3b8fa".split()   # models checked by eye: one whole spoon with a bowl
TEST = "d22c5b4c5cc2464e8c46ccc17d81beae 76b0c5d03b6646d1b12b02c702ef3c63 a4d0136ee5bc431995caaa46022b2d44 653715d7071746f2959bf2000929cc1d b694db3f77c14fd7878e6318106db99d 7e50c46c850548438b52a71a5df6e3fc b2c576aaec4749fc9e41ce3f3d8772b2 901a3f2199b041898265c21744b834ce 95e87822b60044058bcb4b49134cace2 1ef908d6b0fa4c268139c1518a54f61a 02dcc3163b9c41acab7d9163ed53bd1f 1b0cd82e5af340a99034a93b790a9d14 64397dec0ac14f98ae14eef3aac0a5dd 028b07b0a3dc4c2eb383f5d6e139ad72 1bdff14c447f4ce19b45db030e204240 d0cfbeff5b974111bb502289a620ec56 7a321a5dd76442b2999cbad79f5dbdd8 c0a97c5f446641c1bd081c426929c9cc c275d8f344a842e0a989a877aeca0966 292829cc538c43c1aa22f31a59308557 7fe159646f814184b927ce5fddbae597 4d6a094b7200496dadad43549091cac0 590860231989457a8a98e767b6d1218f ba3452a9b65b4edbabb2eb6bcd20720f 4c7cd232cb7d4d75837cd2e67e1e1a00 42b30e293e724c5e9776e0f0538c2c00 b3ab69c0a94f4e82a4690aac6764eaa5 118436c758ac48b28dde9a915221420f ef570f028e544c3fa601a23740b68d7f 39f21197980f450ba0eab4efccff44e1 29df6916d170474ebee6bea7b3a0b9ad 413c09dbdd234415a0d2fa0af4d3509a 4e0e486d1e5a42e2984f5707e2682c2b 399a76d02d7b45f9982adc65eec22a71 432b914c3ff641eab463f3270799fe7b f6882418535d486ca2ad9b6eccd264d2 cb6a89a23afa484d8abf19c6e8c6a6fb 4004e25c4add422e9c0a2e4c094aecd0 2cdb7b9b398244ccbf887aeb1cde8328 2597a1a067ee45ec9cbd2beca51073ac 3999f7c0488241a28b5cc1d66b0f19ac e1376694668c4c4ca9e5ae8fb68feaad".split()   # chosen by eye before any of them was measured
if __name__ == "__main__":
    F = [f for f in sorted(glob.glob(sys.argv[1] + "/*.glb"), key=os.path.getsize) if os.path.basename(f)[:-4] in (TEST if sys.argv[2] == "test" else PRACTICE)]
    with ProcessPoolExecutor(6) as ex: R = [r for r in ex.map(prepare, F)]
    out = {}
    for n, (f, r) in enumerate(R):
        P, s = r["P"], r["s"]; Z, _ = height(P, 260); B, _ = height(P, 260, -1); h = min(len(Z), len(B)); xs = np.nonzero(r["mask"].any(0))[0]; mid = (xs[0] + xs[-1]) // 2; c = np.nonzero(r["mask"][:, mid])[0]; T = (Z[:h] + B[:h])[c.min() + len(c) // 3:c.max() - len(c) // 3, mid - 5:mid + 5]
        out[f"p{n}"] = P[:: 2]; out[f"i{n}"] = np.array([r["V"], (xs[-1] - xs[0]) * s, np.nanmedian(T)]); out[f"n{n}"] = os.path.basename(f)[:-4]
    np.savez_compressed(sys.argv[3], **out); print(len(R), "spoons")

