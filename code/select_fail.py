import json, pandas as pd
def pp(tag):
    df = pd.read_json(f"res/{tag}_results.jsonl", orient="records", lines=True)
    df["pid"] = df["filename"].str.extract(r"/(\d{5})/")[0].astype(int)
    return df.groupby(["pid", "tag"])["correct"].agg(["mean", "size"]).reset_index().set_index("pid")
ref, bin_, tern = pp("ref_r512"), pp("bin_r512"), pp("tern_r512")
meta = [json.loads(l) for l in open("evaluation_metadata.jsonl")]
sel, stats = [], {}
for c in ["counting", "position", "two_object"]:
    ids = ref.index[ref.tag == c]
    ok = [i for i in ids if ref.loc[i, "mean"] == 1.0 and bin_.loc[i, "mean"] == 0.0]
    stats[c] = dict(n_prompts=int(len(ids)), ref_all_right_bin_all_wrong=len(ok), tern_all_wrong_among_those=int(sum(tern.loc[i, "mean"] == 0.0 for i in ok)))
    sel += [(i, c, meta[i]["prompt"]) for i in ok[:2]]
json.dump(dict(selected=sel, stats=stats), open("res/failure_selection.json", "w"), indent=1)
print(json.dumps(stats, indent=1)); [print(s) for s in sel]
