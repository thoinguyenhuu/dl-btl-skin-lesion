import glob, os, shutil, subprocess, sys

code_dir = os.path.dirname(glob.glob("/kaggle/input/**/train.py", recursive=True)[0])
DATA = os.path.dirname(glob.glob("/kaggle/input/**/ISIC_0000000.jpg", recursive=True)[0])

try:
    import torchao
    ver = tuple(int(x) for x in torchao.__version__.split("+")[0].split(".")[:2])
    if ver < (0, 16):
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
except ImportError:
    pass

os.makedirs("/kaggle/working/code", exist_ok=True)
for fn in os.listdir(code_dir):
    src = os.path.join(code_dir, fn)
    if os.path.isfile(src):
        shutil.copy2(src, f"/kaggle/working/code/{fn}")

env = os.environ.copy()
env["PYTHONPATH"] = "/kaggle/working/code:" + env.get("PYTHONPATH", "")
SPLIT = "/kaggle/working/code/split.csv"
OUT = "/kaggle/working/runs"

subprocess.run([
    sys.executable, "/kaggle/working/code/train.py",
    "--run_name", "proposed_no_la_seed0", "--seed", "0", "--epochs", "15",
    "--batch", "64", "--lr", "1e-3",
    "--weighted_ce", "--weight_pow", "0.5", "--tau", "0.0", "--lam", "1.0", "--art_prob", "1.0", "--art_sev", "mixed",
    "--data", DATA, "--split", SPLIT, "--out", OUT, "--workers", "2",
], check=True, env=env)

subprocess.run([
    sys.executable, "/kaggle/working/code/eval_ckpt.py",
    "--ckpt", f"{OUT}/proposed_no_la_seed0/best.pt",
    "--fold", "val", "--severities", "clean", "light", "heavy",
    "--data", DATA, "--split", SPLIT, "--workers", "2",
], check=True, env=env)
