"""Paired validation summaries and fixed-scale before/after figures."""

import math

from optional_artifacts.diagnostics import aggregate_profiles

PAGE_SIZE = (1480, 1440)
PANEL_X = (40, 324, 608, 892, 1176)
PANEL_Y = (178, 492, 806, 1120)


def paired_summary(rows):
    if not rows or [r["sample_id"] for r in rows] != list(range(len(rows))):
        raise ValueError("Complete ordered paired rows required")
    keys = ("psnr", "ssim", "lpips", "l1")
    result = {}
    for name in ("base", "refined"):
        if any(not math.isfinite(r[name][key]) for r in rows for key in keys):
            raise ValueError("Finite paired metrics required")
        result[name] = {
            "metrics": {key:math.fsum(r[name][key] for r in rows)/len(rows) for key in keys},
            "residual_grid_profile": aggregate_profiles([r[name] for r in rows])}
    result["metric_delta_refined_minus_base"] = {
        key:result["refined"]["metrics"][key]-result["base"]["metrics"][key] for key in keys}
    a, b = [result[name]["residual_grid_profile"]["combined"] for name in ("base", "refined")]
    def reduction(key):
        return 100*(a[key]-b[key])/a[key] if a[key] else None
    result["combined_grid_changes"] = {
        "boundary_reduction_percent":reduction("boundary_mean"),
        "interior_reduction_percent":reduction("interior_mean"),
        "boundary_excess_reduction_percent":reduction("boundary_excess"),
        "boundary_to_interior_ratio_delta": (b["boundary_to_interior_ratio"]-a["boundary_to_interior_ratio"]
            if a["boundary_to_interior_ratio"] is not None and b["boundary_to_interior_ratio"] is not None else None)}
    result["per_image_directions"] = {}
    for key in keys:
        sign = 1 if key in ("psnr", "ssim") else -1
        deltas = [sign*(r["refined"][key]-r["base"][key]) for r in rows]
        result["per_image_directions"][key] = {"improved":sum(x>0 for x in deltas),
            "worse":sum(x<0 for x in deltas),"same":sum(x==0 for x in deltas)}
    return result


def native_comparison(target, base, refined):
    import numpy as np
    from evaluation.qualitative import native_triptych
    before, after = native_triptych(target,base), native_triptych(target,refined)
    return np.concatenate((before[:,:128],before[:,128:256],after[:,128:256],
                           before[:,256:384],after[:,256:384]),axis=1)


def render_comparison_page(strips, rows, title):
    from PIL import Image, ImageDraw, ImageFont
    if len(strips)!=4 or len(rows)!=4 or any(s.mode!="RGB" or s.size!=(640,128) for s in strips):
        raise ValueError("Four native five-panel strips required")
    page = Image.new("RGB",PAGE_SIZE,"white")
    draw = ImageDraw.Draw(page)
    def text(x,y,value,size):
        font = ImageFont.load_default(size=size)
        if draw.textbbox((0,0),value,font=font)[2] > PAGE_SIZE[0]-80:
            raise ValueError("Caption exceeds page width")
        draw.text((x,y),value,font=font,fill="black")
    text(40,20,"VALIDATION | Frozen query-token + selected refiner EMA 5000",25)
    text(40,58,title+" | Same baseline selections; no new ranking or training",19)
    for x,label in zip(PANEL_X,("Ground truth","Original","Refined","Original error x4","Refined error x4")):
        text(x,104,label,19)
    for strip,row,y in zip(strips,rows,PANEL_Y):
        a,b=row["base"],row["refined"]
        text(40,y-46,f"Validation {row['sample_id']:08d} | PSNR {a['psnr']:.4f} -> {b['psnr']:.4f} dB | SSIM {a['ssim']:.5f} -> {b['ssim']:.5f}",18)
        text(40,y-23,f"LPIPS {a['lpips']:.6f} -> {b['lpips']:.6f} | L1 {a['l1']:.7f} -> {b['l1']:.7f}",17)
        for i,x in enumerate(PANEL_X):
            panel = strip.crop((128*i,0,128*(i+1),128))
            page.paste(panel.resize((256,256),Image.Resampling.NEAREST),(x,y))
    text(40,1402,"Native 128px RGB, 2x nearest display. Both errors: clip(4*abs(prediction-truth),0,1); shared fixed gain.",16)
    return page
