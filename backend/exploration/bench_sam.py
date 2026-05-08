"""Quick SAM benchmark to diagnose slowness."""
import time, torch
from transformers import SamModel, SamProcessor
from PIL import Image
import numpy as np

model_id = "facebook/sam-vit-base"
print("Loading SAM model...")
t0 = time.time()
processor = SamProcessor.from_pretrained(model_id)
model = SamModel.from_pretrained(model_id).to("mps")
model.eval()
print(f"Model loaded in {time.time()-t0:.1f}s")

for name, param in list(model.named_parameters())[:3]:
    print(f"  {name}: dtype={param.dtype}, device={param.device}")

img = Image.fromarray(np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8))
pts = [[[[320, 320], [200, 200], [400, 400]]]]
labels = [[[1, 1, 0]]]

inputs = processor(images=img, input_points=pts, input_labels=labels, return_tensors="pt")
inputs = {
    k: v.to(torch.float32).to("mps") if v.dtype == torch.float64 else v.to("mps")
    for k, v in inputs.items()
}

# Warmup
print("Warmup run...")
t0 = time.time()
with torch.no_grad():
    _ = model(**inputs)
torch.mps.synchronize()
print(f"SAM inference (cold): {(time.time()-t0)*1000:.0f}ms")

# Timed runs
for i in range(3):
    t0 = time.time()
    with torch.no_grad():
        outputs = model(**inputs)
    torch.mps.synchronize()
    print(f"SAM inference (warm #{i+1}): {(time.time()-t0)*1000:.0f}ms")

# Now test from a background thread (simulates run_in_executor)
import concurrent.futures

def run_in_thread():
    t0 = time.time()
    with torch.no_grad():
        outputs = model(**inputs)
    torch.mps.synchronize()
    return (time.time() - t0) * 1000

with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
    for i in range(3):
        ms = pool.submit(run_in_thread).result()
        print(f"SAM inference (thread #{i+1}): {ms:.0f}ms")

print("\nDone.")
