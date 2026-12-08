import os
import pathlib
import socket
import sys
import types
from unittest.mock import MagicMock

ROOT = pathlib.Path(__file__).resolve().parent.parent
from types import SimpleNamespace
import numpy as np

class OOM(Exception): pass
torch = MagicMock(name="torch")
torch.cuda.device_count.return_value = 1
torch.cuda.OutOfMemoryError = OOM
sys.modules['torch'] = torch
sys.modules['einops'] = MagicMock()
sys.modules['llava'] = MagicMock(); sys.modules['llava.llava_agent'] = MagicMock()
sys.modules['CKPT_PTH'] = types.SimpleNamespace(LLAVA_MODEL_PATH='x')
util = types.ModuleType('SUPIR.util')
ds = SimpleNamespace(edm_steps=50, s_cfg_Quality=7.5, s_cfg_Fidelity=4.0, spt_linear_CFG_Quality=4.0, spt_linear_CFG_Fidelity=1.0)
util.HWC3 = lambda x: x
util.upscale_image = lambda x, s, unit_resolution=32, min_size=1024: x
util.fix_resize = lambda x, s: x
util.convert_dtype = lambda x: x
util.create_SUPIR_model = lambda *a, **k: (MagicMock(), ds)
util.load_ckpt_by_sign = lambda *a, **k: {}
sys.modules['SUPIR'] = types.ModuleType('SUPIR'); sys.modules['SUPIR'].__path__ = [str(ROOT / 'SUPIR')]
sys.modules['SUPIR.util'] = util
sys.modules['SUPIR.utils'] = types.ModuleType('SUPIR.utils'); sys.modules['SUPIR.utils'].__path__ = [str(ROOT / 'SUPIR' / 'utils')]
dev = types.ModuleType('SUPIR.utils.devices'); dev.torch_gc = lambda: None
sys.modules['SUPIR.utils.devices'] = dev

PORT = socket.socket()
PORT.bind(('127.0.0.1', 0))
port = PORT.getsockname()[1]
PORT.close()
sys.argv = ['x', '--use_image_slider', '--log_history', '--port', str(port)]
src = (ROOT / 'gradio_demo.py').read_text()
src = src.replace("block.launch(server_name=server_ip, server_port=server_port, auth=auth, theme=gr.themes.Soft())", "pass")
ns = {'__name__': '__main__'}
os.chdir(ROOT)
exec(compile(src, 'gradio_demo.py', 'exec'), ns)

calls = []
def fake_s1(img, g):
    calls.append('stage1'); return img
def fake_llava(img, t, p, qs=None):
    calls.append('llava'); return 'a fake caption'
def fake_s2(img, prompt, *a):
    calls.append(('stage2', prompt, a[3], a[-1]))
    out = np.zeros((128, 96, 3), dtype=np.uint8)
    return [img, out], '123', 3, '', 'summary'
ns['stage1_process'] = fake_s1
ns['llave_process'] = fake_llava
ns['stage2_process'] = fake_s2

block = ns['block']
block.launch(server_name='127.0.0.1', server_port=port, prevent_thread_lock=True, theme=ns['gr'].themes.Soft())
from gradio_client import Client, handle_file
from PIL import Image
import tempfile
TMP = tempfile.mkdtemp()
Image.fromarray(np.full((64, 48, 3), 120, dtype=np.uint8)).save(TMP + '/in.png')
c = Client('http://127.0.0.1:%d' % port + '', verbose=False)
endpoints = c.view_api(return_format='dict')['named_endpoints']
assert '/simple_enhance' in endpoints, endpoints.keys()
res = c.predict(handle_file(TMP + '/in.png'), 'Stay closer to my original', '4x bigger', True, '', api_name='/simple_enhance')
assert 'Done in' in res[1], res
assert calls == ['stage1', 'llava', ('stage2', 'a fake caption', 4, 'v0-F')], calls
calls.clear()
c.predict(handle_file(TMP + '/in.png'), 'Natural look (recommended)', '2x bigger', True, 'my own text', api_name='/simple_enhance')
assert calls == [('stage2', 'my own text', 2, 'v0-Q')], calls
try:
    c.predict(None, 'Natural look (recommended)', '2x bigger', True, '', api_name='/simple_enhance')
    raise SystemExit('missing photo should have failed')
except Exception as e:
    assert 'Please add a photo first.' in str(e), e
assert len(ns['apply_preset']('Fidelity')) == 14
block.close()
print('UI wiring check passed')
