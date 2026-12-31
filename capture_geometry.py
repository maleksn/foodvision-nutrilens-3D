import compare_depth as c
import numpy as np, asyncio
from pathlib import Path
from unittest.mock import patch
folder=Path.home()/'nutri-run'/'diagnosis'
folder.mkdir(exist_ok=True)
c.OUT=folder
fit=c.main.fit_global_container_plane
for model in ['metric3d','moge2','dav2']:
 def capture(box,points,masks,**kw):
    plane,info=fit(box,points,masks,**kw)
    np.savez(folder/(model+'.npz'),z=points[:,:,2],mask=masks[0],n=plane[0],d=plane[1],center=info['rim_center_3d'],circle=kw['plate_circle'],box=box)
    return plane,info
 with patch.object(c.main,'fit_global_container_plane',capture):
    asyncio.run(c.evaluate(model))
