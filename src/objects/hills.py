import pybullet as p
import numpy as np
import random
from PIL import Image
import os
class Hills:
    def __init__(self,sim):
        terrainShape = p.createCollisionShape(shapeType = p.GEOM_HEIGHTFIELD, meshScale=[.1,.1,24],fileName = "src/images/wm_height_out.png")
        textureId = p.loadTexture("src/images/gimp_overlay_out.png")
        terrain  = p.createMultiBody(0, terrainShape)
        p.changeVisualShape(terrain, -1, textureUniqueId = textureId, rgbaColor=[1,1,1,1])
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)