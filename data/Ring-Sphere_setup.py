import numpy as np
import os

#defining a ring
def ring(n=2000,c=1.0):
    t=np.linspace(0,2*np.pi,n)
    x=c+c*np.cos(t)
    y=np.zeros_like(t)
    z=c*np.sin(t)
    return np.vstack([x,y,z]).T

#defining a sphere
def sphere(n=24000,c=1.0):
    #uniform sampling on sphere centered at (c,0,0)
    u=np.random.rand(n)
    v=np.random.rand(n)
    theta=2*np.pi*u
    phi=np.arccos(2*v-1)

    x=-c+c*np.sin(phi)*np.cos(theta)
    y=c*np.sin(phi)*np.sin(theta)
    z=c*np.cos(phi)
    return np.vstack([x,y,z]).T

#creating both objects
ring_points=ring()
sphere_points=sphere()

#defining the points
points=np.vstack([ring_points,sphere_points])

#finding current file path
script_dir=os.path.dirname(os.path.abspath(__file__))

#defining output file name and path
path=os.path.join(script_dir, "RingSphere_OriginIntersect.txt")

#creating txt file
np.savetxt(path, points)
