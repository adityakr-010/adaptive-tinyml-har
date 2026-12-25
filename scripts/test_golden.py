import numpy as np,subprocess
z=np.load('results/golden.npz')
data=b''.join(bytes([i==0])+x.astype('<f4').tobytes() for i,x in enumerate(z['x'][:8]))
rows=np.array([list(map(int,l.split())) for l in subprocess.check_output(['./build/host-check/host'],input=data).splitlines()])
np.testing.assert_equal(rows[:,0],z['margin'][:8]);np.testing.assert_equal(rows[:,1],z['fallback'][:8]);print('8 chronological vectors passed')
