"""crop.py <out.jpg> <zoom> <picture> x0 y0 x1 y1 [<picture> x0 y0 x1 y1 ...]   pieces of pictures enlarged, side by side"""
import sys, cv2, numpy as np
o, z = sys.argv[1], float(sys.argv[2]); A = sys.argv[3:]; L = []
for i in range(0, len(A), 5):
    im = cv2.imread(A[i]); x0, y0, x1, y1 = [int(float(v)) for v in A[i+1:i+5]]
    c = im[max(0,y0):y1, max(0,x0):x1]; L.append(cv2.resize(c, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC))
h = max(l.shape[0] for l in L); L = [cv2.copyMakeBorder(l, 0, h-l.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(0,0,255)) for l in L]
cv2.imwrite(o, np.hstack(L)); print(np.hstack(L).shape)
