import numpy as np
import os

#definition of loop
def line(n=3000):
    t=np.linspace(-2*np.pi,2*np.pi,n)
    x=np.zeros(n)
    y=np.zeros(n)
    z=t #random z-noise
    return np.vstack([x,y,z]).T

def plane(n=20000):
    # choose grid size so total points ≈ n
    side = int(np.sqrt(n))
    u = np.linspace(-2, 2, side)
    v = np.linspace(-2, 2, side)
    U, V = np.meshgrid(u, v)

    # define a plane: ax + by + cz + d = 0
    # simplest: z = 0 plane with tiny noise
    X = U
    Y = V
    Z = np.zeros_like(U)

    # flatten to (N, 3)
    return np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T


#generating points and combining them
points=np.vstack([line(),plane()])

# ensure the origin is present as a data point
origin=np.array([[0.0,0.0,0.0]])
points=np.vstack([points,origin])

#finding current file path
script_dir=os.path.dirname(os.path.abspath(__file__))

#setting up output file path
path=os.path.join(script_dir, "line_plane.txt")

#generating txt file and uploading it
np.savetxt(path,points)

# also save a small neighborhood around the origin for faster diagnostics
radius=0.2
dist=np.linalg.norm(points,axis=1)
near_origin=points[dist <= radius]
near_path=os.path.join(script_dir, "line_plane_near_origin.txt")
np.savetxt(near_path,near_origin)
