
# Setup {{{
import csv, copy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy import stats
from scipy.signal import butter, filtfilt
from scipy.stats import pearsonr

zIdx = 1

trTypeL = ["noCue", "cue", "mvc"]
musL = ["R_TA", "L_TA", "R_GAS", "L_GAS"]

paperColInch = 7.0
paperDpi = 300
paperFontsize = 17
grNameL = ["Control", "Cerebellar"]
agl = "Angle (deg)"

l, myFontsize = myMplParams()
tableD = "paperFig/table/"
# }}}

# functions {{{

# loadBasic {{{
def loadBasic():
    trF = "dat/trials.xlsx"

    mI2 = pd.read_excel(trF, sheet_name="MarkerL")
    mI = {col: mI2[col].dropna().tolist() for col in mI2.columns}
    segPL = pd.read_excel(trF, sheet_name="SegmentP", index_col=0)
    segNL = pd.read_excel(trF, sheet_name="SegmentN", index_col=0)
    jointL = pd.read_excel(trF, sheet_name="jointL", index_col=0)
    fI = readTrialInofo(trF, strInput=True)
    subI = pd.read_excel(trF, sheet_name="subjectData", index_col=0)
    massI = pd.read_excel(trF, sheet_name="massN", index_col=0)
    musI2 = pd.read_excel(trF, sheet_name="MuscleL")
    musI = {col: musI2[col].dropna().tolist() for col in musI2.columns}


    subI2 = pd.read_excel("参加者情報.xlsx", index_col=0)
    subI2.index = "s" + subI2.index.astype(str)

    fI["trN"] = fI["trN"].astype(int)


    fNL1, fNL2, fNL3 = [], [], []
    for tr in range(len(fI)):
        f = fI.iloc[tr]
        fN = int(f['fileN'])
        fNL1.append(subI["dataD"][f["Subject"]] + f"{fN:04d}" + ".tsv")
        fNL2.append(subI["dataD"][f["Subject"]] + f"{fN:04d}" + "_a.tsv")
        fNL3.append(subI["encD"][f["Subject"]] + f"encorder{fN:03d}" + ".tdms")
    fI = fI.assign(fileN1 = fNL1, fileN2 = fNL2, fileN3 = fNL3)


    g = []
    for tr in range(len(fI)):
        f = fI.iloc[tr]
        g.append(subI["Group"][f["Subject"]])
    fI = fI.assign(Group = g)


    fI = myDictToFI(fI, myCsvToDict("dat/st/stMarker/st_251221.csv"), "trialID", "stMarker")
    fI = myDictToFI(fI, myCsvToDict("dat/st/stEncoder/stE_260104.csv"), "trialID", "stE")
    fI = myDictToFI(fI, myCsvToDict("dat/cue/cue_260103.csv"), "trialID", "cueE")
    fI = myDictToFI(fI, myCsvToDict("dat/interval_260109.csv"), "Subject", "interval")


    intervalDic = myCsvToDict("dat/interval_260109.csv")
    inter = []
    for p in subI.index:
        inter.append(intervalDic[p])
    subI = subI.assign(interval=inter)




    cueMarkerL, stMuscleL, cueMuscleL = [], [], []
    for tr in range(len(fI)):
        f = fI.iloc[tr]
        p, st = f["Subject"], f["stMarker"]
        if type(st) is int:
            Hz1, Hz2 = subI["Hz_marker"][p], subI["Hz_muscle"][p]
            cueMarker = int(st-f["interval"]*Hz1)
            cueMarkerL.append(cueMarker)
            stMuscleL.append(int(st/Hz1*Hz2))
            cueMuscleL.append(int(cueMarker/Hz1*Hz2))
        else:
            cueMarkerL.append("stMarker_UNKNOWN")
            stMuscleL.append("stMarker_UNKNOWN")
            cueMuscleL.append("stMarker_UNKNOWN")
    fI = fI.assign(cueMarker=cueMarkerL, stMuscle=stMuscleL, cueMuscle=cueMuscleL)




    for p in subI.index:
        for trType in trTypeL:
            s = subI.at[p, trType]
            if pd.isna(s):
                continue
            start, end = s.split("-")
            subI.at[p, trType] = (int(start), int(end))

    a = []
    for tr in range(len(fI)):
        f = fI.iloc[tr]
        p, trN = f["Subject"], f["trN"]
        o = "other"
        for trType in trTypeL:
            rng = subI.at[p, trType]
            if pd.isna(rng):
                continue
            start, end = rng
            if start <= trN <= end:
                o = trType
                break
        a.append(o)
    fI = fI.assign(trType = a)

    emgMaxI = {}
    for maxType in ["Max", "90p"]:
        emgMaxI[maxType] = pd.read_csv(f"dat/musMax/{maxType}.csv", index_col=0)

    mriI = pd.read_excel("dat/Naramlization_volume_normCer.xlsx", index_col=0)

    mriI.index = "s" + mriI.index.astype(str)

    return {
        "m": mI,
        "segPL": segPL,
        "segNL": segNL,
        "f": fI,
        "sub": subI,
        "mass": massI,
        "mus": musI,
        "joint": jointL,
        "emgMax": emgMaxI,
        "mri": mriI,
        "sub2": subI2
    }
# }}}

# getIndexByTrialID {{{
def getIndexByTrialID(fI, trialID):
    return fI.index[fI["trialID"] == trialID][0]
# }}}

gIdx = getIndexByTrialID

# kin {{{
def kin(tr):
    f = fI.iloc[tr]
    p = f["Subject"]
    d, ml = markerProcessed(tr)
    stM, cueM, HzM = f["stMarker"], f["cueMarker"], subI["Hz_marker"][p]
    c = com(d, ml, HzM, stM)
    j, jl = calcJoint(d, ml)

    return {"marker":d, "ml":ml, "com":c, "joint":j, "jl":jl}
# }}}

# emgProcessed {{{
def emgProcessed(tr):

    d, ml, fs = readDataMuscle(tr)
    a = []
    for mus in musL:
        a.append(emgProcess(d[ml.index(mus)], fs))

    return a, musL, fs
# }}}

# downsample_pick {{{
def downsample_pick(d, fs, target_fs=100, axis=-1):
    step = int(round(fs / target_fs))
    sl = [slice(None)] * np.asarray(d).ndim
    sl[axis] = slice(None, None, step)
    return np.asarray(d)[tuple(sl)]
# }}}

# CCI {{{
def CCI(m1, m2):
    return 2.0*min(m1, m2)/(m1+m2)
# }}}

# myTTest {{{
def myTTest(a, b, datOut=False, pair=False, prt=False, bySem=False):

    o=[]
    a, b = delNan(a), delNan(b)

    if pair == False:
        T, sp0 = stats.shapiro(a)
        T, sp1 = stats.shapiro(b)
        if sp0>0.05 and sp1>0.05:
            stat, p = stats.ttest_ind(a, b, equal_var=False)
            s1 = f'Welch: p={showP(p)}'
        else:
            stat, p = stats.mannwhitneyu(a, b, alternative='two-sided')
            s1 = f'Man-U: p={showP(p)}'

    elif pair == True:
        c = delNan(list(np.array(a)-np.array(b)))
        T, sp2 = stats.shapiro(c)
        if sp2>0.05:
            stat, p = stats.ttest_rel(a, b)
            s1 = f'Paired t: p={showP(p)}'
        else:
            stat, p = stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
            s1 = f'Wilcoxon: p={showP(p)}'

    if prt==True:
        if bySem == True:
            print(f'Group1: Mean={np.nanmean(a):.3g}, Sem={sem(a):.2g}')
            print(f'Group2: Mean={np.nanmean(b):.3g}, Sem={sem(b):.2g}')
        else:
            print(f'Group1: Mean={np.nanmean(a):.3g}, Sd={np.nanstd(a):.2g}')
            print(f'Group2: Mean={np.nanmean(b):.3g}, Sd={np.nanstd(b):.2g}')
        if pair == False:
            print(f'Shapiro: {showP(sp0)}, {showP(sp1)}')
        else:
            print(f'Shapiro: {showP(sp2)}')

        print(f'{s1}\n')

    if datOut==True:
        return p, stat

# }}}

# calcSv {{{
def calcSv(tr):

    # abs_resid_slope_and_mean {{{
    def abs_resid_slope_and_mean(a, fs):
        a = np.asarray(a, dtype=float)
        t = np.arange(a.size)/fs

        m, b = np.polyfit(t, a, 1)
        r = a - (m * t + b)
        y = np.abs(r)

        slope, _ = np.polyfit(t, y, 1)
        mean_y = y.mean()

        return slope, mean_y
    # }}}


    musL2 = ["TA", "GAS"]
    f = fI.iloc[tr]
    g, p, trID = f["Group"], f["Subject"], f["trialID"]


    if g=="norm":
        h = subI["height"][p]
    elif g=="cer":
        h = subI2["身長"][p]

    # {{{ 1. Kinematics
    stM, cueM, HzM = f["stMarker"], f["cueMarker"], subI["Hz_marker"][p]
    T1s = int(stM+1.0*HzM)


    o = pickleOpe3({"import": True, "export": False}, f"pickle/pKin/{trID}", func=kin, param=tr)
    d, ml, c, j, jl = o["marker"], o["ml"], o["com"], o["joint"], o["jl"]


    cx = c[0]
    cCue, cSt, c1 =  cx[cueM], cx[stM], cx[T1s]
    comInter = cSt - cCue
    comDisturb = c1 - cSt
    comVarSlp, comVarMean = abs_resid_slope_and_mean(cx[cueM:stM], HzM)

    delN = int((stM-cueM)*0.1)

    comSlp = slopeInteg([np.abs(c[1]), c[2], np.maximum(c[2], 0)], [cueM, stM-delN], HzM)

    comY = c[3][stM] - c[3][cueM]
    comYh = comY/(h*10.0)*100.0


    jointInter = list(j[:,stM]-j[:,cueM])
    jointDisturb = list(j[:,T1s]-j[:,stM])

    # }}}

    # {{{ 2. EMG
    HzE = subI["Hz_muscle"][p]
    try:
        st, cue = f["stMuscle"], f["cueMuscle"]

        emg, ml = pickleOpe2({"import": True, "export": False}, f"pickle/pEMG/{trID}", func=emgProcessed, param=tr)
        emg_NormMax = emg/(emgMaxI["Max"].loc[p].to_numpy()[:, None])*100.0
        emg_NormMax_av = emg_NormMax.reshape(2, 2, -1).mean(axis=1)
        emg_Norm90p = emg/(emgMaxI["90p"].loc[p].to_numpy()[:, None])*100.0
        emg_Norm90p_av = emg_Norm90p.reshape(2, 2, -1).mean(axis=1)
        cci_ts = np.array([CCI(emg_Norm90p_av[0, k], emg_Norm90p_av[1, k]) for k in range(emg_Norm90p_av.shape[1])])
        con = np.vstack([emg, emg_NormMax, emg_NormMax_av, emg_Norm90p, emg_Norm90p_av, cci_ts])
        sInterSlope = slopeInteg(con, [cue, st], HzE)



        con2 = np.vstack([emg_Norm90p, emg_Norm90p_av])
        sInterMean = list(np.nanmean(con2[:, cue:st], axis=1))
        cci = CCI(sInterMean[4], sInterMean[5])


        T1 = cue + int(1.0*HzE)
        base = np.mean(emg_Norm90p_av[:, cue-int(1.0*HzE):cue], axis=1)
        cue1s = np.mean(emg_Norm90p_av[:, cue:T1], axis=1)
        forw_trq1 = list(cue1s / base)
        forw_trq2 = list(cue1s - base)
        sFowrSlope = slopeInteg(emg_Norm90p_av, [cue, T1], HzE)

    except:
        sInterSlope = [np.nan] * 17
        sInterMean = [np.nan] * 6
        cci = np.nan
        forw_trq1 = [np.nan] * 2
        forw_trq2 = [np.nan] * 2
        sFowrSlope = [np.nan] * 2


    emgL = ["slp_row_" + m for m in musL] + ["slp_max2_" + m for m in musL]+ ["slp_max2_" + m for m in musL2] + ["slp_p90_" + m for m in musL]+ ["slp_p90_" + m for m in musL2] + ["cci_slope"]
    emgL2 = ["mean90p_" + m for m in musL] + ["mean90p_" + m for m in musL2]
    # }}}

    sv = [comInter] + jointInter + sInterSlope + [comDisturb] + jointDisturb + [cCue, cSt, c1] + sInterMean + [comVarSlp, comVarMean, comSlp[0], comSlp[1], comY, comSlp[2]] + [cci] + forw_trq1 + forw_trq2 + sFowrSlope + [comYh]
    name = ["int_com"] + ["int_" + j for j in jl] + emgL + ["dstrb_com"] + ["dstrb_" + j for j in jl] + ["cue_com", "st_com", "C1_com"]+emgL2 + ["int_comVar_slope", "int_comVar_mean", "dcom", "ddcom", "int_com_y", "ddcom_half"] + ["cci"] + ["fTrq1_TA", "fTrq1_GAS"] + ["fTrq2_TA", "fTrq2_GAS"] + ["fSlp_TA", "fSlp_GAS"] + ["int_com_y_height"]
    assert len(sv) == len(name)

    if p == "sB" and f['trN']>=32:
        for v in range(len(sv)):
            if ("TA" in name[v]) and ("L_TA" not in name[v]):
                print(name[v])
                sv[v] = np.nan

    return sv, name

# }}}

# svAnl {{{ 
def svAnl():

    typColL = ["lightcoral", "cornflowerblue"]
    typColL2 = ["white", "gray"]
    agl, slp = "Angle (deg)", "Slope (%/s)"
    vL = ["cue_com", "int_com", "int_Ankle", "int_Knee", "int_Hip", "slp_p90_TA", "slp_p90_GAS", "int_com_y", "ddcom_half", "cci_slope"]

    # functions {{{

        # pvalL3 {{{
        def pvalL3(a3, prt=False):

            pL3 = []
            for v in range(len(a3)):
                pL2 = []
                for g in range(len(a3[v])):
                    pL1 = []
                    for sub in range(len(a3[v][g])):
                        b = a3[v][g][sub]
                        p, t = myTTest(b[0], b[1], datOut=True)
                        pL1.append(p)
                        if prt==True:
                            print(f'{svL[v]}, g={g}, sub={sub}, p={showP(p)}')
                    pL2.append(pL1)
                pL3.append(pL2)

            return pL3
        # }}}

        # slopeInteg {{{
        def slopeInteg(a, f, fs):
            X = np.arange(f[1]-f[0])/fs
            o = []
            for v in range(len(a)):
                Y = a[v][f[0]:f[1]]
                o.append(np.polyfit(X, Y, 1)[0])
            return o
        # }}}

    # posthoc2 {{{
    def posthoc2(a, nComp=4):

        a = np.array(a)
        result = []


        for j in range(2):

            stat, p = stats.ttest_ind(a[0, j], a[1, j], equal_var=False)
            result.append([f'ax1: 0 vs 1 @ ax2={j}', stat, p])


        for i in range(2):
            stat, p = stats.ttest_rel(a[i, 0], a[i, 1])
            result.append([f'ax2: 0 vs 1 @ ax1={i}', stat, p])

        df = pd.DataFrame(result, columns=['comparison', 'stat', 'p'])

        if nComp == 3:
            use = [1, 2, 3]
        else:
            use = [0, 1, 2, 3]

        _, p_holm, _, _ = multipletests(df.loc[use, 'p'], method='holm')
        df['p_holm'] = np.nan
        df.loc[use, 'p_holm'] = p_holm

        return df
    # }}}

    # anovaText {{{
    def anovaText(anv):
        s = []
        for name, src in [('group effect', 'ax1'),
                          ('condition effect', 'ax2'),
                          ('interaction', 'Interaction')]:
            r = anv[anv['Source'] == src].iloc[0]
            p = f"< 0.001" if r['p-unc'] < 0.001 else f"= {r['p-unc']:.3f}"
            s.append(f"{name}: F({r['DF1']:.0f}, {r['DF2']:.0f}) = {r['F']:.2f}, p {p}")
        return '; '.join(s)
    # }}}

    # staticTest {{{
    def staticTest(A, mylog=False):

        a3, a4, a5 = A

        pL3 = pvalL3(a3)

        # test2: {{{
        pL5 = []

        for v in range(len(a5)):
            pL4 = []

            for g in range(len(a5[0])):

                b = a5[v][g]
                p, t = myTTest(b[0], b[1], datOut=True, pair=True, prt=False)
                pL4.append(p)

            pL5.append(pL4)

        # }}}

        # test3: Group comparison in cue condition{{{
        a7 = a4["mn"][:,:,:,1]
        pL6 = []
        for v in range(len(a7)):
            print(svL[v])

            p, t = myTTest(a7[v,0,:], a7[v,1,:], datOut=True, prt=False)
            g, ci = hedgesGwithCI(a7[v,0,:], a7[v,1,:])
            pL6.append([svL[v], showP(p), g, ci])
            if svL[v] == "int_com":
                print(f"{svL[v]}: Hedges' g = {g:.2f}, 95% CI [{ci[0]:.2f}, {ci[1]:.2f}]")

        # }}}

        # test4: two-way ANOVA and post hoc analysis {{{
        pL7 = []
        for idx, v in enumerate(svL):
            anv = myAnova2(a5[idx], repeated='ax2')
            post = posthoc2(a5[idx], nComp=3)
            pL7.append({"anv": anv, "post": post})


            if v in vL:
                print(f'v = {v}')
                print(anovaText(anv))
                if anv.loc[anv['Source'] == 'Interaction', 'p-unc'].iloc[0] < 0.05:
                    print(post)
        # }}}

        if mylog == True:
            myLog([pL3, pL5, pL6, pL7], tag="hum_svAnl")

        return pL3, pL5, pL6, pL7
    # }}}

    # yearEffects2 {{{
    def yearEffects2(a4,svL,outD):
        yearL=[subI["yearsOld"].tolist()[:10],subI2["年齢"].tolist()[:10]]; cL=["blue","magenta"]; b=a4[:,:,:,1]
        ylL = [agl, agl, "Slope (%/s)"]
        titleL = ["Knee", "Hip", "TA"]
        yrL = [[-1, 1], [-1.7, 0.5], [-0.5, 2]]
        plt.rcParams["font.size"] = myFontsize - 3
        plt.rcParams["font.family"] = "Arial"
        fig,axs=plt.subplots(2,2,figsize=(l, l*1.1),dpi=300)

        for i,(ax,v) in enumerate(zip(axs.ravel(),["int_Knee","int_Hip","slp_p90_TA"])):
            ax.set_xlim(20, 80.1)
            ax.set_xticks(np.arange(20, 80.5, 20))
            ax.set_xlabel("Age (years)");
            ax.set_ylabel(ylL[i])
            ax.set_ylim(yrL[i][0], yrL[i][1])
            vIdx=svL.index(v); b2=b[vIdx]
            txt=[]
            for g in range(2):
                r,p=pearsonr(yearL[g],b2[g]); txt.append(f'{grNameL[g]}: r = {r:.3f}, p = {p:.3g}')
                ax.scatter(yearL[g],b2[g],color=cL[g],label=grNameL[g],s=10, alpha=0.8)

            ax.set_title(titleL[i], fontsize=myFontsize, pad=40)
            ax.text(0.5,1.02,"\n".join(txt), transform=ax.transAxes, ha="center", va="bottom", fontsize=myFontsize-3)
        axs[1,1].axis("off")
        fig.tight_layout()
        fig.subplots_adjust(wspace=0.35, hspace=0.55)
        fig.savefig(f"{outD}/yearEffects.png",dpi=300)
    # }}}

    # paperFig5_post {{{
    def paperFig5_post(a, pL7, svL, diseaseColor=False):
        myCol, myFontsize = myMplParams()
        a = np.asarray(a)

        paramL = ["int_Ankle","int_Knee","int_Hip",
                  "slp_p90_TA","slp_p90_GAS","cci_slope"]
        ylabelL = [agl, agl, agl, slp, slp, "Slope (/s)"]
        yrL = [[-0.5,0.2], [-1,1], [-1.6,1.2],[-0.5,2.2], [-2,15], [-0.1,0.08]]

        vIdx = [svL.index(k) for k in paramL if k in svL]

        vN = len(vIdx)
        grN, pN, tyN = a.shape[1:]

        fig, axL = plt.subplots(
            vN, 1,

            figsize=(myCol*0.23, myCol*1.5),
            squeeze=False
        )
        axL = axL[:,0]

        plt.rcParams['font.size'] = myFontsize - 6
        x = np.arange(grN)
        w = 0.8/max(tyN,1)

        def star(p):
            return "**" if p < .01 else "*" if p < .05 else ""

        def sigbar(ax, x1, x2, y, h, s):
            ax.plot([x1,x1,x2,x2], [y,y+h,y+h,y], c="k", lw=.7)

            ax.annotate(s, xy=((x1+x2)/2, y+h), xytext=(0, -11), textcoords="offset points", ha="center", va="bottom", fontsize=myFontsize+2)

        for i, v in enumerate(vIdx):
            ax = axL[i]


            for ty in range(tyN):
                y = a[v,:,:,ty].mean(1)
                e = a[v,:,:,ty].std(1,ddof=1)/np.sqrt(pN)
                xp = x + (ty-(tyN-1)/2)*w
                ax.bar(xp, y, width=w, yerr=e, capsize=2,
                       color=typColL[ty])

            for g in range(grN):
                xp=x[g]+(np.arange(tyN)-(tyN-1)/2)*w
                for pp in range(pN):
                    col="gray"
                    if diseaseColor and g==1:
                        disease=subI2.iloc[pp]["病名"]
                        col={"SCA31":"gray","SCA6":"green","CCA":"purple"}.get(disease,"k")

                    ax.plot(xp,a[v,g,pp,:],c=col,alpha=.7, lw=1.0 if diseaseColor else .4)



            anv = pL7[v]["anv"]
            post = pL7[v]["post"]

            pInt = anv.loc[
                anv["Source"]=="Interaction", "p-unc"
            ].iloc[0]

            if pInt < .05:
                dy = yrL[i][1] - yrL[i][0]
                y0 = np.nanmax(a[v]) + 0.05*dy
                n = 0


                for g in range(grN):
                    row = post[
                        post["comparison"] == f"ax2: 0 vs 1 @ ax1={g}"
                    ]
                    if len(row):
                        pv = row["p_holm"].iloc[0]
                        s = star(pv)
                        if s:
                            xp = x[g] + (np.arange(2)-0.5)*w
                            sigbar(ax, xp[0], xp[1],y0+n*0.12*dy, 0.015*dy, s)
                            n += 1


                for ty in range(tyN):
                    row = post[
                        post["comparison"] == f"ax1: 0 vs 1 @ ax2={ty}"
                    ]
                    if len(row):
                        pv = row["p_holm"].iloc[0]
                        s = star(pv)
                        if s:
                            xp = x + (ty-(tyN-1)/2)*w
                            sigbar(ax, xp[0], xp[1],y0+n*0.12*dy, 0.015*dy, s)
                            n += 1


            ax.set_ylim(yrL[i][0], yrL[i][1])
            ax.set_xticks(x)

            if i == vN-1:
                ax.set_xticklabels(
                    grNameL, font="Arial",
                    rotation=45, ha="right",
                    rotation_mode="anchor"
                )
                ax.tick_params(axis='x', labelsize=myFontsize+1)
            else:
                ax.tick_params(labelbottom=False)

            ax.axhline(0, color="k", lw=.5)
            ax.set_ylabel(ylabelL[i])

            lo, hi = ax.get_ylim()
            ax.set_yticks(myTicks(
                lo, hi,
                selectKizamiGPT(hi-lo)
            ))

        fig.subplots_adjust(hspace=0.25)
        if diseaseColor == True:
            fig.savefig("paperFig/fig/Fig3_sv_color.png", bbox_inches="tight");plt.close(fig)
        else:
            fig.savefig("paperFig/fig/Fig3_sv.png", bbox_inches="tight");plt.close(fig)


# }}}

    # paperFig {{{
    def paperFig(a4, pL7, svL, outDir, diseaseColor=False):

        # paperFigSingle {{{
        def paperFigSingle(a4, pL7, svL, outF, kStr, yLabel, yr, diseaseColor=False):

            a = np.asarray(a4)

            l, myFontsize = myMplParams()
            plt.rcParams["font.size"] = myFontsize - 4

            fig = plt.figure(figsize=(l*0.22, l*0.25))
            ax = fig.add_subplot(1, 1, 1)

            n_group = a.shape[1]
            n_type = a.shape[3]
            x = np.arange(n_group)
            w = 0.35

            var = svL.index(kStr)


            m = a[var].mean(axis=1)
            s = a[var].std(axis=1, ddof=1) / np.sqrt(a.shape[2])

            ax.axhline(0, lw=0.5, c="k")


            for t in range(n_type):
                xpos = x + (t - (n_type - 1) / 2) * w
                ax.bar(
                    xpos,
                    m[:, t],
                    width=w,
                    yerr=s[:, t],
                    capsize=1,
                    color=typColL[t],

                    error_kw={"elinewidth": 0.7, "capthick": 0.7}
                )
            for g in range(n_group):
                xpos_all = x[g] + (np.arange(n_type) - (n_type - 1) / 2) * w
                for pp in range(a.shape[2]):
                    col="gray"
                    if diseaseColor and g==1:
                        disease=subI2.iloc[pp]["病名"]
                        col={"SCA31":"gray","SCA6":"green","CCA":"purple"}.get(disease,"k")
                    yvals = a[var, g, pp, :]

                    ax.plot(xpos_all, yvals, color=col, alpha=0.35, lw=1.2 if diseaseColor else 0.6)

            ax.set_xticks(x)
            ax.set_xticklabels(grNameL, font="Arial", rotation=45, ha="right", rotation_mode="anchor")
            ax.set_ylabel(yLabel)
            r = yr[1] - yr[0]
            ax.set_ylim(yr[0], yr[1])
            ax.set_yticks(myTicks(yr[0], yr[1], selectKizami(r, n=3)))


            anv = pL7[var]["anv"]
            post = pL7[var]["post"]
            pInt = anv.loc[anv["Source"]=="Interaction", "p-unc"].iloc[0]

            if pInt < .05:
                for g in range(n_group):
                    row = post[post["comparison"] == f"ax2: 0 vs 1 @ ax1={g}"]
                    if len(row):
                        pv = row["p_holm"].iloc[0]
                        stars = pStar(pv)
                        if stars:
                            y = np.nanmax(a[var,g])
                            h = 0.05 * r
                            ax.text(
                                x[g],
                                y + 0.6 * h,
                                stars,
                                ha="center",
                                va="bottom",
                                clip_on=False
                            )

            ax.margins(y=0.2)

            fig.savefig(outF, bbox_inches="tight")
            plt.close(fig)
        # }}}

        reg = ""

        paramL  = ["cue_com", "int_com", "int_com_y", "ddcom_half"]
        yLabelL = ["Position (mm)", "Distance (mm)", "Distance (mm)", "Slope (mm/s$^3$)", "Slope (/s)"]
        yrL = [[0,130], [-5, 18], [-2.1, 0.5], [-6.05, 4.1], [-0.1, 0.04]]

        for kStr, yLabel, yr in zip(paramL, yLabelL, yrL):
            if diseaseColor==False:
                outF = f"{outDir}/Fig2b_{kStr}.png"
            else:
                outF = f"{outDir}/Fig2b_{kStr}_color.png"
            paperFigSingle(a4, pL7, svL, outF, kStr, yLabel, yr, diseaseColor=diseaseColor)
    # }}}

    # svGradual {{{
    def svGradual(a, svL):

        # linear_fit_with_ci {{{
        def linear_fit_with_ci(x, y, alpha=0.05):

            x = np.array(x)
            y = np.array(y)
            m = np.isfinite(x) & np.isfinite(y)
            x = x[m]
            y = y[m]

            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

            n = len(x)
            df = n - 2

            t = stats.t.ppf(1 - alpha/2, df)

            ci_lower = slope - t * std_err
            ci_upper = slope + t * std_err

            return slope, (ci_lower, ci_upper), p_value
        # }}}

        # mean_ci {{{
        def mean_ci(data, alpha=0.05):
            data = np.array(data)
            n = len(data)

            mean = np.mean(data)
            sem = stats.sem(data)


            t = stats.t.ppf(1 - alpha/2, n - 1)

            ci_lower = mean - t * sem
            ci_upper = mean + t * sem

            return mean, (ci_lower, ci_upper)
        # }}}

        # exportOneSampleT {{{
        def exportOneSampleT(s3):
            prmL = ["Position", "Distance"]
            tyL = ["No cue", "With cue"]
            s3 = listToNdarray(dicToList_mod2(s3)).transpose(0,3,1,2)

            a3 = [
                ["", "", "Control", "", "", "Cerebellar"],
                ["", "", "CI (mm/trial)", "p", "", "CI (mm/trial)", "p"]
            ]

            for v in range(len(s3)):
                a3.append([prmL[v]])
                for ty in range(len(s3[v])):
                    a = ["", tyL[ty]]
                    for g in range(len(s3[v][ty])):
                        s4 = s3[v][ty][g]
                        t, p = stats.ttest_1samp(s4, 0)
                        ci = mean_ci(s4)[1]

                        a.append(f"[{ci[0]:.2f}, {ci[1]:.2f}]")
                        a.append(showP(p))

                        if g == 0:
                            a.append("")

                    a3.append(a)

            print(a3)

            with open(f"{tableD}/T1_gradual.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(a3)
        # }}}

        s3 = []

        for vStr in ["st_com", "dstrb_com"]:
            print(vStr)
            a2 = a[svL.index(vStr)]
            s2 = []
            for g in range(len(a2)):
                s1 = []
                for p in range(len(a2[g])):
                    s0 = []
                    for ty in range(len(a2[g][p])):
                        print(g,p,ty)
                        y = a2[g][p][ty]
                        x = np.arange(len(y))
                        o = linear_fit_with_ci(x,y)
                        s0.append(o[0])
                    s1.append(s0)
                s2.append(s1)
            s3.append(s2)
        print(s3)

        exportOneSampleT(s3)

    # }}}

    # paperFigGradual {{{
    def paperFigGradual(a, svL):

        # downDim {{{
        def downDim(a):
            T = len(a)
            G = len(a[0])


            P = len(a[0][0][0][0])

            out = [[] for _ in range(P)]

            for g in range(G):
                for s in range(len(a[0][g])):

                    subj_by_t = [[] for _ in range(T)]

                    for t in range(T):

                        subj_by_t[t] = a[t][g][s]


                    for p in range(P):
                        out[p].append([
                            [trial[p] for trial in subj_by_t[t]]
                            for t in range(T)
                        ])

            return out
        # }}}

        # _plot_subject_panel {{{
        def _plot_subject_panel(ax, y_pair, vStr, v, i, j):
            y = [y_pair[0], y_pair[1]]
            x = [np.arange(len(y[0])), np.arange(len(y[1])) + len(y[0])]

            for ty in range(2):
                yty = np.asarray(y[ty], dtype=float)
                m = np.isfinite(x[ty]) & np.isfinite(yty)
                r, pval = pearsonr(x[ty][m], yty[m])
                a_fit, b_fit = np.polyfit(x[ty][m], yty[m], 1)


                lw = 1.7 if pval < 0.05 else 0.6
                ax.plot(
                    [x[ty].min(), x[ty].max()],[a_fit * x[ty].min() + b_fit, a_fit * x[ty].max() + b_fit],
                    color="deepskyblue",linewidth=lw,zorder=1
                )
                ax.scatter(x[ty], y[ty], s=6, color="black", alpha=0.6, linewidths=0, zorder=3)


            ax.set_xticks(np.arange(0, 61, 20))
            if i in [0, 2]:
                ax.set_xticklabels([])
            ax.set_xlim(-0.7, 60)
            ax.axvline(len(y[0]) - 0.5, color="black", linestyle="--", lw=0.7)


            if vStr == "dstrb_com":
                ax.set_yticks(np.arange(-100, 30, 20))
                ax.set_ylim(-110, 30)
                if j != 0:
                    ax.set_yticks([])
            if v in [0, 20, 26]:
                ax.axhline(0, color="black", lw=0.5)
            if vStr == "st_com":
                y_all = np.concatenate([np.asarray(y[0], dtype=float), np.asarray(y[1], dtype=float)])
                y_min, y_max = np.nanmin(y_all), np.nanmax(y_all)
                yleng = y_max - y_min
                yr0, yr1 = y_min-yleng*0.07, y_max+yleng*0.07
                ax.set_yticks(myTicks(yr0, yr1, selectKizami(yr1-yr0, n=3)))



        # }}}

        n_cols, n_rows = 5, 4

        print(len(a2), len(a2[0]), len(a2[0][0]), len(a2[0][0][0]))

        myCol, myFontsize = myMplParams()
        plt.rcParams['font.size'] = myFontsize-6

        for vStr in ["st_com", "dstrb_com"]:
            v = svL.index(vStr)

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(myCol, myCol*0.85))

            for p in range(len(a2[v])):
                if p<10:
                    pAx = p
                else:
                    pAx = int(subI["order2"].iloc[p]) + 10
                i, j = pAx // n_cols, pAx %  n_cols
                ax = axes[i][j]

                _plot_subject_panel(ax, [a2[v][p][0], a2[v][p][1]], vStr, v, i, j)


                if p >= 10:

                    ax.set_title(f"P{int(subI['order2'].iloc[p]) + 1}", fontsize=myFontsize-6, pad=6)

            fig.tight_layout()
            if vStr == "st_com":
                fig.subplots_adjust(wspace=0.34, hspace=0.45)
            else:
                fig.subplots_adjust(wspace=0.15, hspace=0.45)


            fig.savefig(f"paperFig/FigS1_v{v:02d}_{vStr}.png", dpi=600)
    # }}}

    # posthocTableCsv {{{
    def posthocTableCsv(pL7, svL):

        # fmtp {{{
        def fmtp(p):
            if p < 0.001:
                return "<0.001**"
            elif p < 0.01:
                return f"{p:.3f}**"
            elif p < 0.05:
                return f"{p:.3f}*"
            return f"{p:.3f}"
        # }}}

        nameD = {"int_Hip":"Hip angle", "slp_p90_TA":"TA slope",
                 "slp_p90_GAS":"GAS slope", "cci_slope":"CCI slope"}

        rows = []
        for v in vL:
            idx = svL.index(v)
            anv, post = pL7[idx]["anv"], pL7[idx]["post"]

            pInt = anv.loc[anv["Source"]=="Interaction", "p-unc"].iloc[0]
            if pInt >= 0.05:
                continue

            def getp(comp):
                p = post.loc[post["comparison"]==comp, "p_holm"].iloc[0]
                return fmtp(p)

            rows.append([nameD.get(v, v), getp("ax2: 0 vs 1 @ ax1=0"), getp("ax2: 0 vs 1 @ ax1=1"), "", getp("ax1: 0 vs 1 @ ax2=1")])

        columns = pd.MultiIndex.from_tuples([("", ""), ("Condition comparison", "Control"), ("Condition comparison", "Cerebellar"), ("", ""), ("Group comparison", "With-cue")])

        df = pd.DataFrame(rows, columns=columns)
        df.to_csv(f"{tableD}/posthoc_table.csv", index=False)
        return df
    # }}}

    # hedgesGwithCI {{{
    def hedgesGwithCI(a, b):
        a, b = delNan(a), delNan(b)
        n1, n2 = len(a), len(b)

        sp = np.sqrt(((n1-1)*np.var(a, ddof=1) + (n2-1)*np.var(b, ddof=1)) / (n1+n2-2))
        d = (np.mean(a)-np.mean(b))/sp
        J = 1 - 3/(4*(n1+n2)-9)
        g = J*d

        se = np.sqrt((n1+n2)/(n1*n2) + g**2/(2*(n1+n2-2)))
        ci = [g - 1.96*se, g + 1.96*se]

        return g, ci
    # }}}

        # svTrialInteg {{{
        def svTrialInteg():

            AS = analStructure3(fI, condition=["trType", "Group", "Subject"])
            AS = {"noCue": AS["noCue"], "cue": AS["cue"]}


            print(AS)

            fAS, ASform = unpack(AS), getForm(AS)


            svL = None
            for tr in fAS:
                f = fI.iloc[tr]
                if f["stMarker"] != "NOT_IN_CSV":
                    _, svL = calcSv(tr)
                    break
            if svL is None:
                raise ValueError("No valid trials to define svL")

            a = []
            for tr in fAS:
                f = fI.iloc[tr]
                print(f["trType"], f["trialID"])

                if f["stMarker"] == "NOT_IN_CSV":
                    sv = [np.nan]*len(svL)
                else:

                    sv, _ = calcSv(tr)
                a.append(sv)

            if len(a) != len(fAS):
                print("Warning")
            a2, resTmp = pack(a, ASform)

            return a2, svL

        # }}}

    # }}}

    # main {{{

    a2, svL = pickleOpe3({"import": True, "export": False}, "pickle/sv", func=svTrialInteg)

    a3 = listToNdarray(dicToList_mod2(a2)).transpose(4, 1, 2, 0, 3)
    a4 = {"mn": np.nanmean(a3, axis=4), "sd": np.nanstd(a3, axis=4)}
    a5 = a4["mn"].transpose(0, 1, 3, 2)
    a6 = {"mn": np.nanmean(a4["mn"], axis=2), "sd": np.nanstd(a4["mn"], axis=2), "sem": np.nanstd(a4["mn"], axis=2, ddof=1)/np.sqrt(a4["mn"].shape[2])}

    pL3, pL5, pL6, pL7 = staticTest([a3, a4, a5], mylog=False)

    disColor = False
    paperFig(a4["mn"], pL7, svL, "paperFig/fig", diseaseColor=disColor)
    paperFig5_post(a4["mn"], pL7, svL, diseaseColor=disColor)
    paperFigGradual(a2, svL)
    yearEffects2(a4["mn"], svL, "paperFig")
    svGradual(a3, svL)
    posthocTableCsv(pL7, svL)

    # }}}

# }}}

# tsCalc {{{
def tsCalc(tr, T, baseline=False):

    bp = 1.0
    t1, t2 = T[0], T[1]
    DEBUG = False

    f = fI.iloc[tr]
    p, trID = f["Subject"], f["trialID"]
    print(trID)


    st, cue, Hz = f["stMarker"], f["cueMarker"], subI["Hz_marker"][p]
    try:

        o = pickleOpe3({"import": True, "export": False}, f"pickle/pKin/{trID}", func=kin, param=tr)
        com, j, jl = o["com"], o["joint"], o["jl"]
        d = np.concatenate([com, j])

        if baseline == True:
            b = d[:, int(cue-bp*Hz):cue].mean(axis=1, keepdims=True)
            d -= b

        tmpK = np.array(d)[:, int(st+t1*Hz):int(st+t2*Hz)]
        dsK = downsample_pick(tmpK, Hz, target_fs=100)

    except KeyboardInterrupt:
        raise
    except Exception as e:
        if DEBUG:
            raise
        else:
            print("generate nan")
            tmpK = np.full((7, int(Hz*(t2-t1))), np.nan)
            dsK = downsample_pick(tmpK, Hz, target_fs=100)

    try:
        st, cue, Hz = f["stMuscle"], f["cueMuscle"], subI["Hz_muscle"][p]
        emg, ml = pickleOpe2({"import": True, "export": False}, f"pickle/pEMG/{trID}", func=emgProcessed, param=tr)
        emg_Norm90p = emg/(emgMaxI["90p"].loc[p].to_numpy()[:, None])*100.0
        de = emg_Norm90p.reshape(2, 2, -1).mean(axis=1)
        cci = np.array([CCI(de[0, k], de[1, k]) for k in range(de.shape[1])])
        if baseline == True:
            b = de[:, int(cue-bp*Hz):cue].mean(axis=1, keepdims=True)
            de -= b
            cci -= np.nanmean(cci[int(cue-bp*Hz):cue])
        tmpE = np.array(de)[:, int(st+t1*Hz):int(st+t2*Hz)]
        tmpC = cci[int(st+t1*Hz):int(st+t2*Hz)]
        dsE = downsample_pick(tmpE, Hz, target_fs=100)
        dsC = downsample_pick(tmpC[None, :], Hz, target_fs=100)

    except KeyboardInterrupt:
        raise
    except:
        if DEBUG:
            raise
        else:
            print("generate nan")
            tmpE = np.full((2, int(Hz*(t2-t1))), np.nan)
            tmpC = np.full((1, int(Hz*(t2-t1))), np.nan)
            dsE = downsample_pick(tmpE, Hz, target_fs=100)
            dsC = downsample_pick(tmpC, Hz, target_fs=100)

    return np.concatenate([dsK, dsE, dsC]), ["com", "com_d1", "com_d2", "com_y", "Ankel", "Knee", "Hip", "TA", "GAS", "CCI"]

# }}}

# tsFigSubMean {{{
def tsFigSubMean():
    t1, t2 = -6.0, 1.5
    xrL = [[-5*2.3/3.2, 0], [-5, 0]]
    xticL = [np.arange(-3,0.1,1), np.arange(-5,0.1,1)]
    yrL = [[-0.5,0.15],[-0.61,0.5],[-1.5,0.5],[-2, 6],[-6, 10], [-0.12,0.1]]

    colors = ["red", "blue"]
    intL = list(subI["interval"]); cue = (-np.mean((intL[:10])), -np.mean((intL[10:])))
    agl, mvc = "Angle (deg)", "MVC (%)"

    # functions {{{

    # AS33 {{{
    def AS33(AS):
        AS2 = copy.copy(AS)
        for g in AS:
            for ty in AS[g]:
                for p in AS[g][ty]:
                    if ty == "noCue":
                        AS2[g][ty][p] = AS[g][ty][p][:3]
                    elif ty == "cue":
                        AS2[g][ty][p] = AS[g][ty][p][-3:]
        AS = AS2
        return AS
    # }}}

    # plot_com {{{
    def plot_com(a5, start=0.0, tr_labels=("tr0", "tr1")):

        mn = a5["mn"][0]
        sd = a5["sd"][0]
        colors = ["red", "blue"]
        intL = list(subI["interval"]); cue = (-np.mean((intL[:10])), -np.mean((intL[10:])))

        assert mn.shape == sd.shape and mn.ndim == 3 and mn.shape[0] == 2 and mn.shape[1] == 2

        x = start + 0.01 * np.arange(len(mn[0][0]))

        mpl.rcParams["font.family"] = "Arial"
        mpl.rcParams["font.size"] = paperFontsize
        fig, axes = plt.subplots(1, 2, figsize=(paperColInch, paperColInch*0.4), sharey=True)
        axes[0].set_xlim(-4, 1.5)
        axes[0].set_xticks(np.arange(-4, 1.5, 1))
        axes[1].set_xlim(-5.2, 1.5)
        axes[1].set_xticks(np.arange(-5, 1.5, 1))


        for g in range(2):
            ax = axes[g]

            ax.set_ylim(0, 120)
            ax.set_yticks(np.arange(0, 121, 40))

            ax.margins(x=0)
            for tt in range(2):
                y = mn[g, tt]
                e = sd[g, tt]
                (ln,) = ax.plot(x, y, color=colors[tt])
                ax.fill_between(x, y - e, y + e, color=colors[tt], alpha=0.2)
                ax.axvspan(0, 1, color="gray", alpha=0.2)
                ax.axvline(cue[g], color="k", linestyle="--", linewidth=1)


        axes[0].set_ylabel("Position (mm)")
        fig.tight_layout()
        fig.savefig(f"paperFig/Fig2a_com.png", dpi=paperDpi, bbox_inches="tight")

    # }}}

    # get_a3 {{{
    def get_a3(initTerm=False, baseline=False):
        AS = analStructure3(fI, condition=["Group", "trType", "Subject"], inc="incMovie")
        AS = sample_index_any(AS, drop_keys={"other","mvc"})

        if initTerm == True:
            AS = AS33(AS)

        fAS, ASform = unpack(AS), getForm(AS)
        a = []
        for tr in fAS:
            a0, tsL = tsCalc(tr, [t1, t2], baseline=baseline)
            if len(a0) != 10:
                print("error")
            a.append(a0)
        a, resTmp = pack(a, ASform)

        a2 = listToNdarray(dicToList_mod2(a))
        a3 = np.nanmean(a2, axis=3).transpose(3, 0, 1, 2, 4)

        return a3, tsL
    # }}}

    # plot5 {{{
    def plot5(a, start=0.0):

        ylabelL = [agl, agl, agl, mvc, mvc, "CCI"]
        mn = a["mn"][4:]
        sd = a["sd"][4:]
        vn, gn, tyn, tn = mn.shape
        x = start + 0.01 * np.arange(tn)

        l, myFontsize = myMplParams()
        plt.rcParams["font.size"] = myFontsize - 2
        fig, axes = plt.subplots(vn, gn, figsize=(l*0.7, l*1.4))

        for v in range(vn):
            for g in range(gn):
                ax = axes[v][g]
                ax.set_xlim(xrL[g][0], xrL[g][1])
                ax.set_xticks(xticL[g])
                ax.set_ylim(yrL[v][0], yrL[v][1])
                if v == vn-1:
                    ax.set_xlabel("Time (s)")
                else:
                    ax.tick_params(labelbottom=False)
                if g == 0:
                    ax.set_yticks(myTicks(yrL[v][0], yrL[v][1], selectKizamiGPT(yrL[v][1]-yrL[v][0], n=3)))
                    ax.set_ylabel(ylabelL[v])
                else:
                    ax.tick_params(labelleft=False)

                for ty in range(tyn):
                    y, e = mn[v, g, ty], sd[v, g, ty]
                    ax.plot(x, y, color=colors[ty])
                    ax.fill_between(x, y - e, y + e, color=colors[ty], alpha=0.2)
                    ax.axvline(cue[g], color="k", linestyle="--", linewidth=1)
                    ax.axvline(-0.01, color="k", linewidth=1.3)

        fig.subplots_adjust(wspace=0.15, hspace=0.25)
        fig.savefig("paperFig/Fig3_ts.png", dpi=300, bbox_inches="tight")
    # }}}

    # }}}

    a3, tsL = pickleOpe4({"import": True, "export": False}, f"pickle/ts_a3_all_baseline", func=get_a3, kwargs={"baseline": True, "initTerm": False})
    a5 = {"mn": np.nanmean(a3, axis=3), "sd": np.nanstd(a3, axis=3)}
    plot5(a5, start=t1)


# }}}

# confFigComAcc {{{
def confFigComAcc():
    t1, t2 = -4.0, -0.05

    # data (a4[mn][v,t]) genetation {{{

    AS = analStructure3(fI, condition=["trType", "Group", "Subject"], inc="incMovie")["cue"]

    fAS, ASform = unpack(AS), getForm(AS)
    a = []
    for tr in fAS:
        a0, tsL = tsCalc(tr, [t1, t2])

        a0 = a0[1:3]
        if len(a0)!=2:
            print("error !")
        a.append(a0)
    a, resTmp = pack(a, ASform)

    a2 = listToNdarray(dicToList_mod2(a))

    a3 = np.nanmean(a2, axis=2).transpose(0,2,1,3)


    # }}}

    # graph generation {{{
    intL = list(subI["interval"])
    for g in range(len(a3)):
        a4 = {"mn": np.nanmean(a3[g], axis=1), "sd": np.nanstd(a3[g], axis=1)}

        l, myFontsize = myMplParams()
        plt.rcParams["font.size"] = myFontsize - 3
        plt.rcParams["font.family"] = "Arial"


        vNum = len(a4["mn"])
        fig, axes = plt.subplots(vNum, 1, figsize=(l*0.6, l*0.6))
        x = t1 + 0.01 * np.arange(len(a4["mn"][0]))
        if g == 1:
            cueT = -np.mean((intL[10:]))
        elif g == 0:
            cueT = -np.mean((intL[:10]))

        yLabelL = ["Velocity (mm/s)", "Acceleration (mm/s$^2$)"]
        yL = [[-5, 11, 5, -6, 13], [-60, 61, 20, -60, 60]]
        for v in range(vNum):
            ax = axes[v]
            y, e = a4["mn"][v], a4["sd"][v]


            (ln,) = ax.plot(x, y, color="black")
            ax.fill_between(x, y - e, y + e, color="gray", alpha=0.2)
            ax.axvline(cueT, color="k", linestyle="--", linewidth=1)
            ax.axvline(0, color="k", linewidth=1)


            ax.axhline(0, color="k", linewidth=1)
            ax.set_xlim(-4, 0)
            if v == vNum -1 :
                ax.set_xlabel("Time (s)")
            else:
                ax.set_xticklabels([])

            ax.set_ylabel(yLabelL[v])
            ax.set_yticks(np.arange(yL[v][0], yL[v][1], yL[v][2]))
            ax.set_ylim(yL[v][3], yL[v][4])

        fig.tight_layout()

        fig.savefig(f"paperFig/Fig4c_g{g}.png")
    # }}}

# }}}

# phaseDiagram {{{
def phaseDiagram():

    # functions {{{

    # phaseDiagramData {{{
    def phaseDiagramData():
        AS = analStructure3(fI, condition=["trType", "Group", "Subject"], inc="incMovie")
        AS = AS["cue"]

        fAS, ASform = unpack(AS), getForm(AS)

        a= []
        nanL =[]
        for tr in fAS:
            f = fI.iloc[tr]
            p, trID = f["Subject"], f["trialID"]
            stM, cueM, HzM = f["stMarker"], f["cueMarker"], subI["Hz_marker"][p]

            try:

                a7 = []
                cueT = (cueM-stM)/HzM
                print(cueT)
                phL = {"stance":[cueT-2.5, cueT], "predict":[cueT, -0.3]}

                for ph in phL:
                    o, tsL = tsCalc(tr, [phL[ph][0], phL[ph][1]])
                    a6 = []
                    for musIdx in range(2):
                        a5 = []
                        for dn in range(3):
                            r, p = pearsonr(o[dn], o[7+musIdx])

                            a5.append(r)
                        a6.append(a5)
                    a7.append(a6)
                a.append(a7)

            except Exception as e:

                a.append(np.full((2, 2, 3), np.nan))
                nanL.append(trID)

        a2, resTmp = pack(a, ASform)

        return a2
    # }}}

    # pprFigTrj {{{
    def pprFigTrj():

        fAS = [gIdx(fI, "s3_tr31"), gIdx(fI, "s3_tr31"), gIdx(fI, "s3_tr31")]
        dnL = [0, 1, 2]
        xr = [[54, 62], [-2, 10]]
        yr = [8,48]


        a = []
        for trIdx, tr in enumerate(fAS):
            f = fI.iloc[tr]
            p, trID = f["Subject"], f["trialID"]
            stM, cueM, HzM = f["stMarker"], f["cueMarker"], subI["Hz_marker"][p]

            cueT = (cueM-stM)/HzM
            phL = {"stance":[cueT-2.5, cueT], "predict":[cueT, -0.3]}

            ph = "predict"; musIdx = 1
            o, tsL = tsCalc(tr, [phL[ph][0], phL[ph][1]])
            a.append([o[dnL[trIdx]], o[7+musIdx]])

        xLabelL = ["Position (mm)", "Velocity (mm/s)",  "Acceleration (mm/s$^2$)"]
        plt.rcParams["font.size"] = myFontsize - 5
        plt.rcParams["font.family"] = "Arial"


        fig, axes = plt.subplots(1, 2, figsize=(l*0.6, l*0.28))

        for v in range(len(a)-1):
            ax = axes[v]
            ax.set_xlim(xr[v][0], xr[v][1])
            ax.set_xticks(myTicks(xr[v][0], xr[v][1], selectKizami(xr[v][1]-xr[v][0], n=3)))
            ax.set_ylim(yr[0], yr[1])
            ax.set_yticks(myTicks(yr[0], yr[1], selectKizami(yr[1]-yr[0], n=3)))
            ax.plot(a[v][0], a[v][1], lw=0.8, color="k")
            ax.set_xlabel(xLabelL[v])
            if v == 0:
                ax.set_ylabel("MVC (%)")
            else:
                ax.set_yticklabels([])
        fig.subplots_adjust(wspace=0.25)
        fig.savefig("paperFig/fig/Fig5a_trj.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # }}}

    # pprFigCoeff {{{
    def pprFigCoeff(b, pL):
        yrL = [[-0.5, 0.5], [0, 0.8]]
        b = b[:,:,0:2,:,:]
        colL = ["white", "gainsboro"]
        colL2 = ["royalblue", "magenta"]

        b2={"mn":np.nanmean(b,axis=4),"sd":np.nanstd(b,axis=4, ddof=1)/np.sqrt(np.sum(~np.isnan(b), axis=4))}

        plt.rcParams["font.size"] = myFontsize - 5
        plt.rcParams["font.family"] = "Arial"

        for m in range(2):
            fig, axs = plt.subplots(1, 2, figsize=(l*0.6, l*0.3))

            for ph in range(2):
                ax = axs[ph]
                if m == 0:
                    ax.axhline(0, color="k", linewidth=0.8)
                ax.set_ylim(yrL[m][0], yrL[m][1])
                mn = b2["mn"][m][ph]
                sd = b2["sd"][m][ph]

                n_cat = mn.shape[0]
                n_series = mn.shape[1]

                x = np.arange(n_cat)
                width = 0.35

                for s in range(n_series):
                    ax.bar(
                        x + (s - (n_series - 1) / 2) * width,
                        mn[:, s],
                        width=width,
                        yerr=sd[:, s],
                        capsize=3,
                        color = colL[s],
                        edgecolor="k", linewidth=0.4,
                    )

                data = b[m][ph]
                n_subj = data.shape[-1]

                for s in range(n_series):
                    xpos = x + (s - (n_series - 1) / 2) * width
                    for i in range(n_cat):
                        jitter = (np.random.rand(n_subj) - 0.5) * width * 0.5
                        ax.scatter(
                            np.full(n_subj, xpos[i]) + jitter,
                            data[i, s, :],
                            s=7,
                            color=colL2[s],
                            alpha=0.6,
                            zorder=3
                        )

                for i in range(n_cat):
                    if pL[m, ph, i] < 0.01: mark = "**"
                    elif pL[m, ph, i] < 0.05: mark = "*"
                    else: continue
                    xpos = x[i] + (np.arange(n_series) - (n_series - 1) / 2) * width
                    ymax = np.nanmax(b[m, ph, i, :, :])
                    yrng = np.nanmax(b[m, ph, :, :, :]) - np.nanmin(b[m, ph, :, :, :])
                    if yrng == 0: yrng = 1
                    y = ymax + 0.22 * yrng
                    h = 0.015 * yrng
                    ax.plot([xpos[0], xpos[1]], [y, y], color="k", linewidth=0.8, zorder=4)
                    ax.text(np.mean(xpos), y + h, mark, ha="center", va="bottom", fontsize=12, zorder=5)


                ax.set_xticks(x)
                ax.set_xticklabels(["Position", "Velocity"], font="Arial", rotation=45, ha="right", rotation_mode="anchor")
                if ph == 0:
                    ax.set_ylabel("Correlation coefficient")
                else:
                    ax.set_ylabel("")
                    ax.set_yticklabels([])
            fig.subplots_adjust(wspace=0.2, bottom=0.25, left=0.18, right=0.95)
            plt.savefig(f"paperFig/Fig5b_m{m}.png", dpi=300)
            plt.close()
    # }}}

    # corrGroupStat {{{
    def corrGroupStat(b):

        b = np.asarray(b)

        s = np.full(b.shape[:3] + (6,), np.nan)
        pL = np.full(b.shape[:3], np.nan)

        for mus in range(b.shape[0]):
            for ph in range(b.shape[1]):
                for xdx in range(b.shape[2]):
                    a0, a1 = b[mus,ph,xdx,0], b[mus,ph,xdx,1]
                    p, _ = myTTest(a0, a1, datOut=True, pair=False)
                    s[mus,ph,xdx] = [np.nanmean(a0), sem(a0, nan_policy='omit'),
                                      np.nanmean(a1), sem(a1, nan_policy='omit'),
                                      p, hedgesG(a0, a1)]
                    pL[mus,ph,xdx] = p
        return s, pL
    # }}}

    # corrTableCsv {{{
    def corrTableCsv(s, fname=f"{tableD}/corr_table.csv"):
        musL = ["TA", "GAS"]
        kinL = ["Position", "Velocity"]
        phL = ["Non-prediction period", "Prediction period"]

        rows = []
        for mus in range(2):
            rows.append([musL[mus], ""] + [""]*9)
            for xdx in range(2):
                row = ["", kinL[xdx]]
                for ph in range(2):
                    m0, se0, m1, se1, p, g = s[mus,ph,xdx]

                    ps = "<0.001**" if p < 0.001 else f"{p:.3f}{'**' if p < 0.01 else '*' if p < 0.05 else ''}"
                    row += [f"{m0:.3f} ± {se0:.3f}", f"{m1:.3f} ± {se1:.3f}", ps, f"{g:.3f}"]
                    if ph == 0:
                        row += [""]
                rows.append(row)

        col = pd.MultiIndex.from_tuples([
            ("", ""), ("", ""),
            (phL[0], "Control"), (phL[0], "Cerebellar"), (phL[0], "p"), (phL[0], "Hedges' g"), ("", ""),
            (phL[1], "Control"), (phL[1], "Cerebellar"), (phL[1], "p"), (phL[1], "Hedges' g")
        ])

        df = pd.DataFrame(rows, columns=col)
        df.to_csv(fname, index=False)
        return df
    # }}}

    # hedgesG {{{
    def hedgesG(a, b):
        a, b = delNan(a), delNan(b)
        n1, n2 = len(a), len(b)
        sp = np.sqrt(((n1-1)*np.var(a, ddof=1) + (n2-1)*np.var(b, ddof=1)) / (n1+n2-2))
        d = (np.mean(a)-np.mean(b))/sp
        J = 1 - 3/(4*(n1+n2)-9)
        return J*d
    # }}}

    # }}}

    # main {{{
    pprFigTrj()
    a2 = pickleOpe3({"import": True, "export": False}, f"pickle/phase", func=phaseDiagramData)

    a2 = listToNdarray(dicToList_mod2(a2))
    a3 = np.nanmean(a2, axis=2)
    a4 = a3.transpose(3, 4, 2, 0, 1)
    b = a3.transpose(3,2,4,0,1)

    s, pL = corrGroupStat(b)

    pprFigCoeff(b, pL)
    corrTableCsv(s)

    return b

    # }}}

# }}} 

# }}} 

I = loadBasic()
mI, segPL, segNL, fI, subI, massI, musI, jointL, emgMaxI, mriI, subI2 = (I["m"], I["segPL"], I["segNL"], I["f"], I["sub"], I["mass"], I["mus"], I["joint"], I["emgMax"], I["mri"], I["sub2"])

svAnl()  # Analysis and plotting of kinematics and EMG
tsFigSubMean()  # Output of kinematic and EMG time-series plots
confFigComAcc()  # Generation of CoM kinematics time-series plots
phaseDiagram()  # Analysis and plotting of correlations between CoM kinematics and muscle activity



