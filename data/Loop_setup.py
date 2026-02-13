import numpy as np
import os
import gzip

#definition of loop
def loop(n=15000):
    t=np.linspace(0,2*np.pi,n)
    x=np.cos(t)
    y=np.sin(t)
    z=np.zeros_like(t)
    return np.vstack([x,y,z]).T

#generating points
points=loop()

#finding current file path
script_dir=os.path.dirname(os.path.abspath(__file__))

#setting up output file path
path=os.path.join(script_dir, "Loop.txt.gz")

#generating compressed txt file and uploading it
with gzip.open(path,"wt") as f:
    np.savetxt(f,points)
