# Beauty & Retouching User Guide (FX5)

## Quick Start
1. Open **Filters → Face Lock (NVIDIA Maxine) → Beauty & Retouching**.
2. Check **Enable Beauty**.
3. Choose a **Beauty Preset** (`Natural` for everyday streams, `Studio` for talking-head videos, `Glamour` for stronger retouching, `Soft Focus` for stylized softness) or customize sliders individually.
4. Choose **Processing Quality**:
   - **Performance (`256×256` ROI):** Lowest GPU cost for gaming streams.
   - **Balanced (`384×384` ROI, Default):** Recommended balance of quality and speed.
   - **High (`512×512` ROI):** Finest texture preservation for close-up recording.

## Recommended Recipes
- **Natural Webcam:** Beauty Preset `Natural`, `Detail Preservation = 80%`, `Skin Brightness = 0%`, Stabilization `Responsive Lock`.
- **Gaming Streamer:** `Processing Quality = Performance`, `Skin Smoothing = 25%`, `Detail Preservation = 80%`, Stabilization `Responsive Lock`.
- **Talking-Head Recording:** `Processing Quality = High`, Beauty Preset `Studio`, optional `Scale Lock`.
- **Maximum Natural Texture:** `Skin Smoothing = 15–20%`, `Detail Preservation = 85–95%`, neutral color sliders.

## Known Visual Limitations
- Landmark masks cannot segment beards, mustaches, glasses, or hands covering the face; reduce **Skin Smoothing** or increase **Detail Preservation** if facial hair softens too much.
- **Teeth Whitening** uses conservative low-chroma + luminance filtering inside the open mouth and stays inactive when the mouth is closed.
- **Highlight Softening / Shine** compresses bright specular highlights rather than performing physical specular separation.
- **Granular Resets:** Every beauty control has a compact right-aligned reset-arrow icon on the same row (muted at default, full contrast when modified, switching **Beauty Preset** to `Custom` if other preset sliders remain active). Subgroup headers (**Beauty Quality**, **Skin Texture**, **Skin Tone and Lighting**, **Localized Retouching**) reset independently, and the **Beauty & Retouching** group reset icon remains available even when Beauty is disabled.
