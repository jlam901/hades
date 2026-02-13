import numpy as np
import os
import gzip

#definition of figure 8
def figure8(n=15000):
    t=np.linspace(0,2*np.pi,n)
    x=np.sin(t)
    y=np.sin(t)*np.cos(t)
    z=np.zeros_like(t)  #one dimension so no z-direction
    return np.vstack([x,y,z]).T

#generating points
points=figure8()

#finding current file path
script_dir=os.path.dirname(os.path.abspath(__file__))

#setting up output file path
path=os.path.join(script_dir, "Figure8.txt.gz")

#generating compressed txt file and uploading it
with gzip.open(path,"wt") as f:
    np.savetxt(f,points)
