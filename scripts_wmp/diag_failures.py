import sys, numpy as np
sys.path.insert(0, "scripts_wmp")
from analyze_diag import load, auc, ridge_cv
P = load("results/diag1", "ep_*_s*.npz")
GOAL = np.array([.16, 0.])
rows = []
for d in P:
    T = len(d["step"])
    for e in d["events"]:
        j = min(e["end"]+30, T-1); i = e["obj"]; h = d["size"][i, 2]
        p = d["pos"][j, i]; bottom = p[2]-h/2
        r = np.linalg.norm(p[:2]-GOAL)
        rel_end = d["pos"][e["end"]-1, i, 2]-d["rest_z"][i]
        still_held = d["hand"][j, i] > 0
        if e["success"]: cat = "placed"
        elif still_held: cat = "still in hand"
        elif r > .06: cat = "dropped away from tower"
        elif bottom < .01: cat = "on table next to tower"
        else: cat = "on tower but not counted / fell later"
        rows.append(dict(e, cat=cat, r=r, bottom=bottom, rel_end=rel_end, d=d))
def show(sel, name):
    from collections import Counter
    c = Counter(x["cat"] for x in sel); n = len(sel)
    print(f"{name}: n={n}  " + ", ".join(f"{k} {v/n*100:.0f}%" for k, v in c.most_common()))
show(rows, "all hold events")
show([x for x in rows if x["placed_before"] == 1], "attempts at box 2")
show([x for x in rows if x["placed_before"] >= 2], "attempts at box 3-4")
t = np.array([x["tilt"] for x in rows]); tr = np.array([x["tilt_release"] for x in rows]); ok = np.array([x["success"] for x in rows])
print("tilt at release (last held block) vs success:")
for lo, hi in ((0,5),(5,10),(10,15),(15,20),(20,90)):
    m = (tr>=lo)&(tr<hi); print(f"  {lo}-{hi}: n={m.sum()} success {ok[m].mean()*100 if m.sum() else -1:.0f}%")
lo5 = [x for x in rows if x["tilt"] < 5]
show(lo5, "events with tilt<5 at lift"); print("   median hold length (blocks)", np.median([x["end"]-x["start"] for x in lo5]), "vs all", np.median([x["end"]-x["start"] for x in rows]))
# events per box attempt: how many grasps before success
from collections import defaultdict
att = defaultdict(int)
for d in P:
    for e in d["events"]: att[(d["scene"], e["placed_before"])] += 1
print("grasp events per stack level:", {k: round(np.mean([v for (s,l),v in att.items() if l==k]),2) for k in range(4)})
# success predictability from latent vs stack-level baseline
groups = np.array([x["d"]["scene"] for x in rows])
lvl = np.array([[x["placed_before"]==k for k in range(4)] for x in rows], np.float32)
print("success AUC from stack level only:", round(auc(ridge_cv(lvl, ok.astype(float), groups, lam=1.), ok), 2))
for name, sel in (("box2 attempts", [x["placed_before"]==1 for x in rows]),):
    m = np.array(sel); X = np.stack([x["d"]["latent"][x["start"]+2].astype(np.float32) for x in rows])[m]
    print(f"{name}: success AUC from latent at lift+2 = {auc(ridge_cv(X, ok[m].astype(float), groups[m]), ok[m]):.2f}  tilt>10 AUC = {auc(ridge_cv(X, t[m], groups[m]), t[m]>10):.2f}")
print("\n-- dropped-away events: state at the last held block (release) --")
dr = [x for x in rows if x["cat"] == "dropped away from tower"]
R = []
for x in dr:
    d, i, k = x["d"], x["obj"], x["end"]-1
    p = d["pos"][k, i]; h = d["size"][i, 2]
    R.append([np.linalg.norm(p[:2]-GOAL), p[2]-h/2, x["r"], x["tilt_release"], x["end"]-x["start"], d["pos"][min(x["end"]+30, len(d["step"])-1), i, 2] < 0])
R = np.array(R)
print(f"n={len(R)}  release xy-dist to goal: median {np.median(R[:,0])*100:.1f}cm (p25 {np.percentile(R[:,0],25)*100:.1f}, p75 {np.percentile(R[:,0],75)*100:.1f})")
print(f"  release height of box bottom above table: median {np.median(R[:,1])*100:.1f}cm (p25 {np.percentile(R[:,1],25)*100:.1f}, p75 {np.percentile(R[:,1],75)*100:.1f})")
print(f"  final xy-dist to goal: median {np.median(R[:,2])*100:.1f}cm ; fell off table: {R[:,5].mean()*100:.0f}%")
print(f"  hold length median {np.median(R[:,4]):.0f} blocks vs placed {np.median([x['end']-x['start'] for x in rows if x['success']]):.0f}")
print("  release dist buckets: <3cm %d, 3-6cm %d, 6-12cm %d, >12cm %d" % tuple(((R[:,0]>=a)&(R[:,0]<b)).sum() for a,b in ((0,.03),(.03,.06),(.06,.12),(.12,9))))
ok_rel = []
for x in rows:
    if x["success"]:
        d, i, k = x["d"], x["obj"], x["end"]-1; ok_rel.append(np.linalg.norm(d["pos"][k, i, :2]-GOAL))
print(f"placed events: release xy-dist to goal median {np.median(ok_rel)*100:.1f}cm")
