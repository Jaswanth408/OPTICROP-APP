"""
Generates a synthetic agricultural dataset shaped like the well-known
Crop_recommendation.csv (22 crops x 100 samples, 8 columns).
Ranges below are approximate per-crop agronomic ranges used only to build
a realistic, working demo dataset for the OptiCrop pipeline.
"""
import numpy as np
import pandas as pd

np.random.seed(42)

# name: (N_range, P_range, K_range, temp_range, humidity_range, ph_range, rainfall_range)
CROPS = {
    "rice":        ((60,100),(35,60),(35,45),(20,27),(80,85),(5.0,7.0),(180,300)),
    "maize":       ((60,100),(35,60),(15,25),(18,26),(55,75),(5.5,7.0),(60,110)),
    "chickpea":    ((20,60),(60,80),(75,85),(17,21),(14,20),(6.0,9.0),(65,105)),
    "kidneybeans": ((20,60),(60,80),(15,25),(15,25),(18,24),(5.5,6.0),(60,150)),
    "pigeonpeas":  ((20,40),(60,80),(15,25),(18,37),(30,70),(4.5,7.5),(90,200)),
    "mothbeans":   ((0,40),(30,60),(15,25),(24,32),(30,65),(3.5,9.9),(25,70)),
    "mungbean":    ((0,40),(30,60),(15,25),(27,32),(80,90),(6.0,7.5),(30,60)),
    "blackgram":   ((20,60),(55,80),(15,25),(25,35),(60,70),(6.0,7.5),(60,70)),
    "lentil":      ((0,30),(60,80),(15,25),(18,30),(60,70),(6.0,7.5),(40,70)),
    "pomegranate": ((0,40),(5,20),(25,45),(18,25),(85,95),(6.0,7.0),(100,110)),
    "banana":      ((80,120),(70,95),(45,55),(25,30),(75,85),(5.5,6.5),(90,120)),
    "mango":       ((0,40),(15,40),(25,45),(27,37),(45,55),(4.5,7.0),(65,95)),
    "grapes":      ((0,40),(120,145),(195,205),(15,40),(80,84),(5.5,6.5),(65,75)),
    "watermelon":  ((80,120),(5,20),(45,55),(24,27),(80,90),(6.0,7.0),(40,50)),
    "muskmelon":   ((80,120),(5,20),(45,55),(27,30),(90,95),(6.0,7.0),(20,30)),
    "apple":       ((0,40),(120,145),(195,205),(20,24),(90,95),(5.5,6.5),(100,125)),
    "orange":      ((0,40),(5,20),(5,15),(10,35),(90,95),(6.0,8.0),(100,120)),
    "papaya":      ((30,70),(40,70),(45,55),(23,44),(90,95),(6.5,7.0),(40,250)),
    "coconut":     ((0,40),(5,40),(25,35),(25,30),(90,100),(5.5,6.5),(140,230)),
    "cotton":      ((100,140),(35,60),(15,25),(22,27),(75,85),(5.5,7.0),(60,110)),
    "jute":        ((60,100),(35,60),(35,45),(23,27),(70,90),(6.0,7.5),(150,200)),
    "coffee":      ((80,120),(15,40),(25,35),(23,28),(50,70),(6.0,7.5),(150,200)),
}

N_PER_CROP = 100
rows = []
for label, (nr, pr, kr, tr, hr, phr, rr) in CROPS.items():
    for _ in range(N_PER_CROP):
        rows.append({
            "N": np.random.randint(nr[0], nr[1] + 1),
            "P": np.random.randint(pr[0], pr[1] + 1),
            "K": np.random.randint(kr[0], kr[1] + 1),
            "temperature": round(np.random.uniform(*tr), 6),
            "humidity": round(np.random.uniform(*hr), 6),
            "ph": round(np.random.uniform(*phr), 6),
            "rainfall": round(np.random.uniform(*rr), 6),
            "label": label,
        })

df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("/home/claude/opticrop/Crop_recommendation.csv", index=False)
print(df.shape)
print(df.head())
