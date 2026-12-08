"""Unified label spaces shared by training, export and the Android app.

Every public dataset labels a different subset of conditions. We map them all
onto these lists. A value of -1 in a manifest means "this dataset doesn't tell
us" and is ignored by the loss (masked training).
"""

ROUTER_LABELS = ["fundus", "oct", "other"]
ROUTER_DISPLAY = ["Fundus photo", "OCT B-scan", "Not a retinal image"]

FUNDUS_LABELS = [
    "normal",
    "dr",
    "glaucoma_suspect",
    "amd",
    "cataract_media_opacity",
    "hypertensive_retinopathy",
    "pathologic_myopia",
    "rvo",
    "rao",
    "erm",
    "csr",
    "macular_hole",
    "disc_edema",
    "drusen",
    "laser_scars",
    "tessellation",
    "optic_disc_pallor",
]
FUNDUS_DISPLAY = [
    "Normal fundus",
    "Diabetic retinopathy",
    "Glaucoma suspect (disc cupping)",
    "Age-related macular degeneration",
    "Cataract / media opacity",
    "Hypertensive retinopathy",
    "Pathologic myopia",
    "Retinal vein occlusion",
    "Retinal artery occlusion",
    "Epiretinal membrane",
    "Central serous chorioretinopathy",
    "Macular hole",
    "Optic disc edema",
    "Drusen",
    "Laser scars (PRP/focal)",
    "Tessellated fundus",
    "Optic disc pallor",
]

DR_GRADES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "PDR"]

FUNDUS_SEG = ["microaneurysm", "hemorrhage", "hard_exudate", "soft_exudate", "optic_disc", "optic_cup"]
FUNDUS_SEG_DISPLAY = ["Microaneurysms", "Hemorrhages", "Hard exudates", "Cotton-wool spots", "Optic disc", "Optic cup"]
FUNDUS_SEG_COLORS = ["#FF3B30", "#FF9500", "#FFD60A", "#E5E5EA", "#30D158", "#0A84FF"]

OCT_LABELS = ["normal", "amd", "cnv", "drusen", "dme", "erm", "rvo", "rao", "vmi"]
OCT_DISPLAY = [
    "Normal OCT",
    "Age-related macular degeneration",
    "Choroidal neovascularization (wet AMD)",
    "Drusen",
    "Diabetic macular edema",
    "Epiretinal membrane",
    "Retinal vein occlusion (macular edema)",
    "Retinal artery occlusion",
    "Vitreomacular interface disease (VMT / hole)",
]

OCT_SEG = ["fluid_any", "irf", "srf", "ped"]
OCT_SEG_DISPLAY = ["Retinal fluid (any)", "Intraretinal fluid", "Subretinal fluid", "Pigment epithelial detachment"]
OCT_SEG_COLORS = ["#64D2FF", "#0A84FF", "#BF5AF2", "#FF9F0A"]

TASKS = {
    "router": dict(labels=ROUTER_LABELS, display=ROUTER_DISPLAY),
    "fundus_cls": dict(labels=FUNDUS_LABELS, display=FUNDUS_DISPLAY),
    "oct_cls": dict(labels=OCT_LABELS, display=OCT_DISPLAY),
    "fundus_seg": dict(labels=FUNDUS_SEG, display=FUNDUS_SEG_DISPLAY, colors=FUNDUS_SEG_COLORS),
    "oct_seg": dict(labels=OCT_SEG, display=OCT_SEG_DISPLAY, colors=OCT_SEG_COLORS),
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
