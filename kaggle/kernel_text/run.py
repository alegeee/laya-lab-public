# Kaggle job: multi-task Laya training laya-text v1 (text tasks only, no move). Outputs laya-text-v1-fp16.safetensors + mt_meta.json
import glob, os, shutil, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.48", "safetensors", "huggingface_hub"], check=True)
src = os.path.dirname(glob.glob("/kaggle/input/**/train_kaggle.py", recursive=True)[0])
for f in ("train_kaggle.py", "tasks.py"): shutil.copy(os.path.join(src, f), "/kaggle/working/")
subprocess.run([sys.executable, "/kaggle/working/train_kaggle.py"], check=True, cwd="/kaggle/working")
from safetensors.torch import load_file, save_file
sd = load_file("/kaggle/working/laya-mt.safetensors")
save_file({k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}, "/kaggle/working/laya-text-v1-fp16.safetensors")
for f in glob.glob("/kaggle/working/laya-mt*.safetensors"):
    if not f.endswith("-fp16.safetensors"): os.remove(f)        # keep the download small
print("OUTPUT:", sorted(os.listdir("/kaggle/working")))
