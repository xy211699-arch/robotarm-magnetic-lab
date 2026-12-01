"""Rebuild the public aggregate from the archived 800-trajectory benchmark."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset(root, split, out):
    membership = {eid: group for group, ids in split.items() for eid in ids}
    paths = sorted((root / "episodes").glob("[0-9]" * 6 + "/meta.json"))
    assert len(paths) == len(membership) == sum(map(len, split.values())) == 800
    rows, poses = [], defaultdict(set)
    for path in paths:
        m = json.loads(path.read_bytes())
        eid = m["episode_id"]
        grp = membership[eid]
        frames = m["frames"]
        assert [f["time_s"] for f in frames] == list(range(30))
        assert all((path.parent / f["rgb"]).is_file() for f in frames)
        assert m["end"]["time_s"] == 30 and not m["end"]["terminated"]
        states = [f["target_visibility"]["status"] for f in frames]
        assert set(states) <= {"visible", "out_of_view"}
        pairs = list(zip(states[3:-1], states[4:]))
        mode = m["provenance"].get("turn_sampling", {}).get("mode", "original_mild")
        action = m["reset"].get("turn_sampling", {}).get("action_family", "original_mild")
        poses[grp].add(m["anchor_id"])
        rows.append(dict(episode=eid, split=grp, anchor=m["anchor_id"], lesion=m["lesion_label"],
                         start_policy=mode, action_family=action, windows=len(pairs),
                         entry=pairs.count(("out_of_view", "visible")), exit=pairs.count(("visible", "out_of_view"))))
    assert sum(map(len, poses.values())) == len(set.union(*poses.values()))
    with (out / "trajectory-split.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for name in split:
        part = [r for r in rows if r["split"] == name]
        groups[name] = dict(episodes=len(part), poses=len(poses[name]), lesions=dict(Counter(r["lesion"] for r in part)),
                            **{k: sum(r[k] for r in part) for k in ("windows", "entry", "exit")})
    recipes = Counter((r["start_policy"], r["action_family"]) for r in rows)
    return groups, [dict(policy=k[0], action=k[1], n=v) for k,v in sorted(recipes.items())], rows


def task_metrics(source, tracker=False):
    events = source["events"] if tracker else source["events_by_cause"]["field_boundary"]["predicted_current"]
    location = source["localization"] if tracker else source["localization"]["all_visible"]
    turns = {}
    for name in ("after_observed_turn", "during_forecast_turn"):
        t = source["turns"][name]
        n = t["moving_windows"]
        turns[name] = dict(correct=round(t["positive_direction_fraction"]*n), n=n, total=t["eligible_windows"],
                           both=t["visible_at_both"], error=t["displacement_error"]["mean_diameter_pct"])
    return dict(visibility_f1=source["visibility"]["f1"], median_error=location["median_diameter_pct"],
                turns=turns, **{k:{s:events[k][s] for s in ("tp","fp","fn","positives","f1")} for k in ("entry","exit")})


def cluster_difference(scores, baseline, rows):
    # Average trajectories within starting pose. Resample whole poses within lesion site.
    starts = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["split"] == "test":
            eid = row["episode"]
            starts[row["lesion"]][row["anchor"]].append(scores[eid]-baseline[eid])
    means = [[np.mean(x) for _,x in sorted(group.items())] for _,group in sorted(starts.items())]
    rng = np.random.default_rng(42)
    draws = np.zeros(5000)
    for g in means:
        draws += rng.choice(g, size=(len(draws),len(g)), replace=True).sum(axis=1)
    draws /= sum(map(len,means))
    return dict(mean=float(np.mean(np.concatenate(means))), ci95=np.quantile(draws,[.025,.975]).tolist())


def save_example(root, out, npz):
    eligible = (npz["status0"] == "out_of_view") & (npz["status1"] == "visible")
    indices = np.flatnonzero(eligible)
    i = indices[np.argmax(npz["turn1"][indices])]
    eid,t = int(npz["episode_id"][i]),int(npz["source_second"][i])
    base = root / "episodes" / f"{eid:06d}"
    frames = json.loads((base / "meta.json").read_bytes())["frames"]
    side, gap = 136, 7
    sheet = Image.new("RGB", (5*side+4*gap,side), "white")
    for j,frame in enumerate(frames[t-3:t+2]):
        with Image.open(base/frame["rgb"]) as im:
            tile = im.convert("RGB").resize((side,side),Image.Resampling.LANCZOS)
        if frame["lesion_xy"] is not None:
            x,y = np.array(frame["lesion_xy"])*side
            ImageDraw.Draw(tile).ellipse((x-4,y-4,x+4,y+4),outline="#43eff4",width=2)
        sheet.paste(tile,(j*(side+gap),0))
    sheet.save(out/"entry-example.jpg",quality=92,subsampling=0)
    return dict(episode=eid,t=t,angle=float(npz["turn1"][i]),statuses=[f["target_visibility"]["status"] for f in frames[t-3:t+2]])


def extract(root, out):
    hashes = {}
    def file(rel):
        path=root/rel
        hashes[rel]=digest(path)
        return path
    def data(rel):
        return json.loads(file(rel).read_bytes())
    def arrays(rel):
        with np.load(file(rel),allow_pickle=False) as f:
            return {k:f[k] for k in f.files}
    split=data("models/split.json")
    out.mkdir(parents=True,exist_ok=True)
    groups,recipes,rows=dataset(root,split,out)
    base=data("models/report.json")
    probe=data("probe/site_probe_report.json")
    revised=data("改进预测器/neighborhood/comparison.json")
    own=data("改进预测器/self/comparison.json")
    tr=data("改进预测器/tracking/test_report.json")
    wm=data("DINO-WM/comparison.json")
    ref=arrays("reports/temporal/test_windows.npz")
    tracked=arrays("改进预测器/tracking/test_windows.npz")
    w=arrays("DINO-WM/test_windows.npz")
    expected=[(e,t) for e in split["test"] for t in range(3,29)]
    for win in (w,ref,tracked):
        assert list(zip(win["episode_id"],win["source_second"])) == expected
        for key in ("true0","true1","turn0","turn1"):
            np.testing.assert_allclose(win[key],ref[key],equal_nan=True)
    for key,actual in (("entry",(w["status0"]=="out_of_view")&(w["status1"]=="visible")),
                       ("exit",(w["status0"]=="visible")&(w["status1"]=="out_of_view"))):
        np.testing.assert_array_equal(actual,tracked[key+"_true"])
        assert int(actual.sum()) == groups["test"][key]
    features, tasks, episode_means = {},{},{}
    for key in ("copy_last","linear","gru","transformer","transformer_no_plan","self","spatial"):
        f = {"self":own,"spatial":revised}[key]["test_features"]["spatial"] if key in ("self","spatial") else base["test"][key]
        features[key]=dict(overall=f["overall"]["cosine"],site=f["site"]["cosine"],high=f["movement"]["high"]["cosine"])
        episode_means[key]={int(i):v["cosine"] for i,v in f["per_episode"].items()}
        labels = {"self":own,"spatial":revised}[key]["test_reference_point"]["spatial"] if key in ("self","spatial") else probe["test"][key]
        tasks[key]=task_metrics(labels)
    for key in ("dino_wm","mean_action"):
        f=wm["features"][key]
        features[key]=dict(overall=f["overall"]["cosine"],site=f["site"]["cosine"],high=f["high_motion"]["cosine"])
        scores=w[key+"_cosine"]
        episode_means[key]={eid:float(scores[w["episode_id"]==eid].mean(dtype=float)) for eid in split["test"]}
        np.testing.assert_allclose(scores.mean(dtype=float),features[key]["overall"])
        tasks[key]=task_metrics(wm["reference_points"][key])
    for key in ("static","tracking"):
        tasks[key]=task_metrics(tr["models"][key],tracker=True)
    tasks["true_future"]=task_metrics(wm["reference_points"]["true_future"])
    for key,means in episode_means.items():
        np.testing.assert_allclose(np.mean(list(means.values())), features[key]["overall"], atol=2e-7)
        features[key]["delta_copy_by_pose"]=cluster_difference(means,episode_means["copy_last"],rows)
    consistency=data("改进预测器/配对复核.json")["event_visibility_consistency"]
    for event in ("entry","exit"):
        pred=tracked["tracking_"+event+"_pred"]
        truth=tracked[event+"_true"]
        agrees=tracked["tracking_visibility_pred"] if event=="entry" else ~tracked["tracking_visibility_pred"]
        assert int((pred & truth & agrees).sum())==consistency[event]["hits_with_matching_future_visibility"]
    info=dict(groups=groups,recipes=recipes,features=features,tasks=tasks,consistency=consistency,
              test_support=dict(patches=int(w["dino_wm_cosine"].size),site_patches=int(w["site_mask"].sum()),
                                high_windows=int((w["movement"]==2).sum())),
              example=save_example(root,out,w),source_sha256=hashes)
    (out/"metrics.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,default=HERE/"data")
    args=p.parse_args()
    extract(args.archive,args.out)
