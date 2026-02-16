import pybullet as p
import numpy as np
import random

class Hills:
    def __init__(self,sim):
        terrainShape = p.createCollisionShape(shapeType = p.GEOM_HEIGHTFIELD, meshScale=[.1,.1,24],fileName = "src/imgs/wm_height_out.png")
        textureId = p.loadTexture("src/imgs/gimp_overlay_out.png")
        terrain  = p.createMultiBody(0, terrainShape)
        p.changeVisualShape(terrain, -1, textureUniqueId = textureId)
        p.changeVisualShape(terrain, -1, rgbaColor=[1,1,1,1])