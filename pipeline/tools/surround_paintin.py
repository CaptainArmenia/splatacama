"""An image model paints what is vague in a picture, for surround_made.py: FLUX.2 klein 4B (Apache 2.0), on this Mac, about a minute a picture of 2448x864. Always through tools/capped.sh.

usage: uv run -q --no-project --python 3.12 --with mflux==0.25.0 python tools/surround_paintin.py <jobs.json>
jobs.json: [{"seed": 1, "prompt": "...", "images": [<dir>/made/start.png, <dir>/made/rock.png], "w": 2448, "h": 864, "out": "one.png"}, ...]
The first time: the model, 8.6 GB (local_files_only=False). Several seeds, then choose by eye against the satellite picture.
"""
import sys,time,json
from huggingface_hub import snapshot_download
from mflux.models.common.config import ModelConfig
from mflux.models.flux2.variants import Flux2KleinEdit
import mlx.core as mx
from mflux.callbacks.instances.memory_saver import MemorySaver
from mflux.models.common.vae.tiling_config import TilingConfig
m=Flux2KleinEdit(model_config=ModelConfig.flux2_klein_4b(),model_path=snapshot_download('mflux-community/flux2-klein-4b-mflux-q8',local_files_only=True))
m.tiling_config=TilingConfig(); m.callbacks.register(MemorySaver(model=m,keep_transformer=True,keep_text_encoder=True,cache_limit_bytes=10**9))          # (without it 20 GB and more for one picture)
for j in json.load(open(sys.argv[1])):
    t=time.time(); m.generate_image(seed=j['seed'],prompt=j['prompt'],image_paths=j['images'],num_inference_steps=j.get('steps',4),width=j['w'],height=j['h']).save(j['out']); print(j['out'],round(time.time()-t),'s, at most',round(mx.get_peak_memory()/1e9,1),'GB',flush=True); mx.reset_peak_memory()
