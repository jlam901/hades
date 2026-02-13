import numpy as np
import os

#definition of loop
def two_circles(n=15000,center=(0,0,0)):
    t=np.linspace(0,2*np.pi,n)
    x=np.cos(t)+center[0]
    y=np.sin(t)+center[1]
    z=np.zeros_like(t) #random z-noise
    return np.vstack([x,y,z]).T

#generating points and combining them
loop1=two_circles(center=(0.5,0,0))
loop2=two_circles(center=(-0.5,0,0))
points=np.vstack([loop1,loop2])

#finding current file path
script_dir=os.path.dirname(os.path.abspath(__file__))

#setting up output file path
path=os.path.join(script_dir, "two_circles.txt")

#generating txt file and uploading it
np.savetxt(path,points)
