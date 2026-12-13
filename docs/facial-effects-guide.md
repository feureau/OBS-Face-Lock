# Facial Effects User Guide (FX1–FX3)

## Enabling Facial Reshaping
1. Open **Filters → Face Lock (NVIDIA Maxine) → Facial Reshaping**.
2. Check **Enable Facial Reshaping**.
3. Adjust **Master Reshaping Strength (%)** (`100%` default) and any combination of:
   - **Eye Size (%)** (`-100%` reduces, `+100%` enlarges), or enable **Independent Eye Adjustment** for separate **Left Eye Size** and **Right Eye Size**.
   - **Nose Size (%)**, **Nose Width (%)**, **Nose Length (%)**.
   - **Face Width (%)**, **Cheek Width (%)**, **Lower Face Width (%)** (`-100%` slims, `+100%` widens).

## Independent Operation & Mirroring
- Facial Reshaping works **with or without** Position/Scale/Rotation Lock enabled.
- **Mirror horizontally** is applied in output space after tracking and reshaping, so anatomical **Left Eye Size** and **Right Eye Size** always correspond to your physical left and right eyes.
- Turning off **Enable Facial Reshaping** or leaving all sliders at `0%` bypasses the reshaping shader completely.
