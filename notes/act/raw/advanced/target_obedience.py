"""Does the ACT of act_cm_match follow the 9 target values when they are not one-to-one? (CPU, recorded frames)

For recorded frames after a block is lifted, before the carry direction shows, feed the recorded images and joints with every one of the 27 target
assignments (one-hot) and see to which box the predicted action chunk goes: nearest class mean of the demonstrations'
joint targets CHUNK_T frames later (class = box of the held block). Reports how often the chosen box equals the target
given for the held block, split by one-to-one / shared target and by whether the target agrees with the scene.
Usage: CUDA_VISIBLE_DEVICES="" .venv/bin/python notes/act/raw/advanced/target_obedience.py CKPT [n_episodes] [root]"""
import itertools, sys
from collections import defaultdict
import numpy as np, torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

ckpt, n_ep = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12
root = sys.argv[3] if len(sys.argv) > 3 else "datasets/local/matching_v1_tgt"
LIFTED = (454, 1174, 1894)  # 150 frames after the gripper closes on block 0, 1, 2: the arm pose does not tell the box yet (leave-one-out
# nearest mean 34-50%), the demonstrated joint target 99 frames later does (about 99%)
CHUNK_T = 99
ds = LeRobotDataset("local/" + root.split("/")[-1], root=root)
pol = ACTPolicy.from_pretrained(ckpt).eval().to("cpu")
pre, post = make_pre_post_processors(pol.config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": "cpu"}})
start = np.asarray(ds.meta.episodes["dataset_from_index"])
cols = ds.hf_dataset.with_format("numpy")
act = lambda i: np.asarray(cols[int(i)]["action"])[:7]
tgt = {e: np.asarray(cols[int(start[e])]["observation.state"])[9:].reshape(3, 3).argmax(1) for e in range(len(start))}
means = np.stack([[np.mean([act(start[e] + LIFTED[b] + CHUNK_T) for e in tgt if tgt[e][b] == k], 0) for k in range(3)] for b in range(3)])
stat = defaultdict(lambda: [0, 0, 0])
for e in range(0, len(start), max(1, len(start) // n_ep)):
    for b in range(3):
        it = ds[int(start[e]) + LIFTED[b]]
        combos = list(itertools.product(range(3), repeat=3))
        st = it["observation.state"][None].repeat(27, 1).clone()
        st[:, 9:] = torch.nn.functional.one_hot(torch.tensor(combos), 3).flatten(1).float()
        batch = {k: it[k][None].repeat(27, 1, 1, 1) for k in ("observation.images.front", "observation.images.wrist")}
        batch["observation.state"] = st
        with torch.no_grad():
            pred = post(pol.predict_action_chunk(pre(batch))[:, CHUNK_T])[:, :7].numpy()
        choice = np.linalg.norm(pred[:, None] - means[b][None], axis=-1).argmin(1)
        for c, k in zip(combos, choice):
            shared = sum(x == c[b] for x in c) > 1
            others = [c[i] for i in range(3) if i != b]
            key = (b, "one-to-one" if len(set(c)) == 3 else "held block shares its box" if shared else "other two share")
            s = stat[key]; s[0] += 1; s[1] += int(k == c[b]); s[2] += int(k == tgt[e][b])
            if tuple(c) == tuple(tgt[e]): s = stat[(b, "true assignment")]; s[0] += 1; s[1] += int(k == c[b]); s[2] += 1 * (k == tgt[e][b])
print(ckpt)
for k in sorted(stat): n, a, t = stat[k]; print(f"{('bridge','cylinder','triangle')[k[0]]:9s} {k[1]:28s} follows the given target {a}/{n} ({a/n*100:.0f}%)  goes to the scene's true box {t}/{n} ({t/n*100:.0f}%)")
