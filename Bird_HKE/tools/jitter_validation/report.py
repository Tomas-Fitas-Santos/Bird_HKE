"""Publication figures and LaTeX tables; all plotted values come from the CSVs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .core import mean
from .synthetic import MOTIONS, COMPARE, clean_motion
from .real import REGIMES

LABELS={"nj":"Normalized jitter","raw_acceleration":"Raw acceleration",
        "acceleration_error":"Acceleration error","velocity_error":"Velocity error",
        "position_error":"Position error","spectral_raw":"Raw high-band RMS",
        "spectral_residual":"Residual high-band RMS","lag_frames":"Signed delay",
        "reference_nj":"Reference NJ","reference_speed":"Reference speed",
        "reference_acceleration":"Reference acceleration","reference_turn_deg":"Reference turn"}
plt.rcParams.update({"font.size":9,"axes.labelsize":9,"axes.titlesize":9,
                    "legend.fontsize":7,"pdf.fonttype":42,"ps.fonttype":42,
                    "figure.dpi":150,"axes.spines.top":False,"axes.spines.right":False})


def save(fig,out,name):
    fig.savefig(out/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(out/f"{name}.png",bbox_inches="tight",dpi=220)
    plt.close(fig)


def curve(ax,d,x,y,label=None,band=False,**kw):
    z=d.groupby(x)[y]
    mid=z.mean()
    ax.plot(mid.index,mid.values,marker="o",markersize=3,label=label,**kw)
    if band:
        lo,hi=z.quantile(.025),z.quantile(.975)
        ax.fill_between(mid.index,lo.values,hi.values,alpha=.12)


def plots(data,out):
    out.mkdir(parents=True,exist_ok=True)
    s=data["synthetic_motion"]
    d=data["synthetic_discrimination"]
    ref=data["reference_noise"]
    fig,ax=plt.subplots(2,2,figsize=(7.1,5.0),layout="constrained")
    # Clean versus corrupted across motion types, with no incompatible units
    # on the same axis. Compare discrimination on a common probability scale.
    for metric in ("nj","raw_acceleration","spectral_raw"):
        a=d[(d.scope=="mixed_motion")&(d.noise_kind=="iid")&(d.metric==metric)]
        ax[0,0].plot(a.sigma_px,a.auc,"o-",label=LABELS[metric])
    ax[0,0].axhline(.5,ls=":",color=".5")
    ax[0,0].set(xlabel="Prediction noise SD (px/axis)",ylabel="AUROC",ylim=(0,1.04),title="(a) Clean vs. corrupted motion")
    ax[0,0].legend()
    for motion in ("stationary","uniform","curved","reversal"):
        a=s[(s.motion==motion)&(s.noise_kind=="iid")&
            (s.speed_parameter==(0 if motion=="stationary" else 4))]
        curve(ax[0,1],a,"sigma_px","nj",motion.replace("_"," "),band=True)
    ax[0,1].set(xlabel="Prediction noise SD (px/axis)",ylabel="Normalized jitter",title="(b) Response to injected noise")
    ax[0,1].legend()
    a=ref[ref.prediction_sigma_px==0]
    curve(ax[1,0],a,"reference_sigma_px","acceleration_error","Acceleration error")
    ax[1,0].set(xlabel="Reference noise SD (px/axis)",ylabel=r"Acceleration error (px/s$^2$)",title="(c) Reference-noise contamination")
    bx=ax[1,0].twinx()
    curve(bx,a,"reference_sigma_px","nj","NJ",color="C1")
    bx.set_ylabel("NJ (same predictions)",color="C1")
    bx.spines["right"].set_visible(True)
    # Genuine turns, zero error; show both metrics on separate axes.
    g=data["geometry"]
    g=g[(g.ratio==1)&(g.epsilon_px==1)]
    for speed in (1,5,20):
        curve(ax[1,1],g[g.previous_px==speed],"turn_deg","nj",f"{speed} px/frame")
    ax[1,1].set(xlabel="Genuine direction change (deg)",ylabel="Normalized jitter",title="(d) Failure case: true direction changes")
    ax[1,1].legend()
    save(fig,out,"main_metric_validation")

    fig,ax=plt.subplots(2,2,figsize=(7.1,5.3),layout="constrained")
    for a,metric in zip(ax.ravel(),("nj","raw_acceleration","acceleration_error","velocity_error")):
        for motion in MOTIONS:
            z=s[(s.motion==motion)&(s.noise_kind=="iid")&(s.speed_parameter==(0 if motion=="stationary" else 4))]
            curve(a,z,"sigma_px",metric,motion.replace("_"," "),band=True)
        a.set(xlabel="Prediction noise SD (px/axis)",ylabel=LABELS[metric])
    ax[0,0].legend(ncol=2)
    save(fig,out,"supp_motion_noise")

    fig,ax=plt.subplots(1,2,figsize=(7.1,3.0),layout="constrained")
    e=data["epsilon_synthetic"]
    for a,motion in zip(ax,("stationary","reversal")):
        z=e[(e.motion==motion)&(e.speed_parameter==(0 if motion=="stationary" else 4))]
        for sig in (.25,1,4):
            curve(a,z[z.sigma_px==sig],"epsilon_px","nj",f"{sig} px noise")
        a.set(xscale="log",yscale="symlog",xlabel="Epsilon (px)",ylabel="Mean NJ",title=motion)
        a.legend()
    save(fig,out,"supp_epsilon")

    fig,ax=plt.subplots(1,2,figsize=(7.1,3.0),layout="constrained")
    fr=data["frequency"]
    for a,metric in zip(ax,("nj","raw_acceleration")):
        for motion in fr.motion.unique():
            curve(a,fr[(fr.motion==motion)&(fr.rms_per_axis_px==2)],"cycles_per_frame",metric,motion)
        a.set(xlabel="Noise frequency (cycles/frame)",ylabel=LABELS[metric])
    ax[0].legend()
    save(fig,out,"supp_frequency")

    fig,ax=plt.subplots(1,2,figsize=(7.1,3.0),layout="constrained")
    z=data["scale_fps"]
    for a,metric in zip(ax,("nj","raw_acceleration")):
        for fps in sorted(z.fps.unique()):
            curve(a,z[(z.motion=="curved")&(z.noise_amplitude_original_px==1)&(z.fps==fps)],
                  "spatial_scale",metric,f"{fps} FPS")
        a.set(xscale="log",xlabel="Spatial scaling factor",ylabel=LABELS[metric])
    ax[0].legend(ncol=2)
    save(fig,out,"supp_scale_fps")

    fig,ax=plt.subplots(2,2,figsize=(7.1,5.0),layout="constrained")
    z=data["failure_cases"]
    for a,(kind,metric) in zip(ax.ravel(),(("delay","nj"),("delay","position_error"),
                                             ("attenuation","nj"),("attenuation","velocity_error"))):
        for motion in ("uniform","curved","pause_burst","reversal"):
            curve(a,z[(z.motion==motion)&(z.speed_parameter==4)&(z.distortion==kind)],"level",metric,motion)
        a.set(xlabel="Injected delay (frames)" if kind=="delay" else "Motion amplitude factor",
              ylabel=LABELS[metric])
    ax[0,0].legend()
    save(fig,out,"supp_failure_cases")

    # Actual representative signals generated by the exact experimental code.
    fig,ax=plt.subplots(2,3,figsize=(7.1,4.0),layout="constrained")
    for a,motion in zip(ax.ravel(),MOTIONS):
        g=clean_motion(motion,4.)
        t=np.arange(len(g))/30
        for j,label in enumerate(("x","y")):
            a.plot(t,g[:,j]-g[0,j],label=label)
        a.set(title=motion.replace("_"," "),xlabel="Time (s)",ylabel="Displacement (px)")
    ax[0,0].legend()
    save(fig,out,"supp_clean_trajectories")

    if "real_correlations" in data:
        c=data["real_correlations"]
        c=c[(c.level=="macro_video")&(c.scope=="common_triplets")&(c.scenario=="FD")&(c.grouping=="speed_group")]
        fig,ax=plt.subplots(figsize=(3.5,2.7),layout="constrained")
        for metric in ("raw_acceleration","acceleration_error","velocity_error"):
            d=c[c.metric==metric].set_index("group").reindex(REGIMES)
            ax.plot(np.arange(5),d.rho,"o-",label=LABELS[metric])
        ax.set(xticks=np.arange(5),xticklabels=["V. slow","Slow","Normal","Fast","V. fast"],
               ylabel="Mean within-video Spearman rho",ylim=(-1.05,1.05))
        ax.axhline(0,color=".6",ls=":")
        ax.legend()
        save(fig,out,"real_motion_correlations")


def num(x,precision=3):
    return f"{x:.{precision}f}" if np.isfinite(x) else "--"


def tables(data,out):
    out.mkdir(parents=True,exist_ok=True)
    d=data["synthetic_discrimination"]
    d=d[(d.scope=="mixed_motion")&(d.noise_kind=="iid")]
    lines=[r"\begin{table}[t]",r"\caption{Discrimination between clean and corrupted synthetic trajectories across the prespecified mixture of motion conditions. AUROC measures the probability that a corrupted trajectory receives a higher score.}",r"\label{tab:nj_discrimination}",r"\centering\footnotesize",r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrr@{}}",r"\hline",r"Metric & 0.25 & 0.5 & 1 & 2 & 4 \\",r"\hline"]
    for metric in ("nj","raw_acceleration","spectral_raw","acceleration_error"):
        z=d[d.metric==metric].set_index("sigma_px")
        lines.append(LABELS[metric]+" & "+" & ".join(num(z.auc.get(x,np.nan)) for x in (.25,.5,1,2,4))+r" \\")
    lines += [r"\hline",r"\end{tabular*}",r"\end{table}"]
    (out/"synthetic_discrimination.tex").write_text("\n".join(lines)+"\n")
    if "real_correlations" not in data:
        return
    c=data["real_correlations"]
    c=c[(c.level=="macro_video")&(c.scope=="common_triplets")&(c.scenario=="FD")&(c.grouping=="speed_group")]
    lines=[r"\begin{table}[t]",r"\caption{Mean within-video Spearman correlations of normalized jitter with temporal metrics across reference-speed groups, using common valid triplets from the FD models.}",r"\label{tab:nj_real_correlations}",r"\centering\footnotesize",r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrr@{}}",r"\hline",r"Metric & V. slow & Slow & Normal & Fast & V. fast \\",r"\hline"]
    for metric in ("raw_acceleration","acceleration_error","velocity_error"):
        z=c[c.metric==metric].set_index("group")
        lines.append(LABELS[metric]+" & "+" & ".join(num(z.rho.get(k,np.nan),2) for k in REGIMES)+r" \\")
    lines += [r"\hline",r"\end{tabular*}",r"\end{table}"]
    (out/"real_correlations.tex").write_text("\n".join(lines)+"\n")
