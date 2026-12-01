"""Deployment wrappers: student checkpoints (train_student.py) and SDPA-fused BinTF -> step6h(s_norm (B,82), c_norm (B,13,6)) -> (B,82) fp32, compiled."""
import os, sys, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.environ.get('EMU_CODE', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tomas_emulator_code')))   # tomas-emulator model code (vendored), as tomas_emulator.py EMU_CODE
from model_v8 import ConvMLPStep
from frontier_bintf_infer import BinTF
import frontier_bintf_infer as FI
dev = 'cuda'

class SdpaBinTF(nn.Module):
    """same math as BinTF (norm_first TransformerEncoder), attention via F.scaled_dot_product_attention with fused qkv (profile_emu_fwd_20261109)"""
    def __init__(s, m):
        super().__init__(); s.m = m; s.H = 4
    def forward(s, s0, cond_seq):
        m = s.m; B = s0.shape[0]; N = FI.N_BINS; T = 12
        nk, mk = s0[:, :N], s0[:, N:2 * N]; gas = s0[:, 2 * N:]
        tok = torch.cat([torch.stack([nk, mk], -1), torch.stack([gas, torch.zeros_like(gas)], -1)], 1)
        glob = torch.cat([gas, cond_seq[:, 1:1 + T].flatten(1)], 1)
        x = m.tok_in(torch.cat([tok, glob.unsqueeze(1).expand(B, N + 2, -1)], -1)) + m.bin_emb
        for Lr in m.enc.layers:
            h = Lr.norm1(x); a = Lr.self_attn
            qkv = F.linear(h, a.in_proj_weight, a.in_proj_bias).view(B, N + 2, 3, s.H, -1).permute(2, 0, 3, 1, 4)
            o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(B, N + 2, -1)
            x = x + F.linear(o, a.out_proj.weight, a.out_proj.bias)
            h = Lr.norm2(x); x = x + Lr.linear2(F.gelu(Lr.linear1(h)))
        d = m.head(m.norm(x)).reshape(B, N + 2, T, 2).permute(0, 2, 1, 3)
        base = torch.cat([nk, mk, gas], -1).unsqueeze(1)
        return (base + torch.cat([d[:, :, :N, 0], d[:, :, :N, 1], d[:, :, N:, 0]], -1))[:, -1]

class ConvAR(nn.Module):
    def __init__(s, net, steps=12): super().__init__(); s.net = net; s.steps = steps
    def forward(s, x, c):
        for j in range(s.steps): x = s.net(x, c[:, j + 1])
        return x
class Mlp6(nn.Module):
    def __init__(s, net): super().__init__(); s.net = net
    def forward(s, x, c): return s.net(x, torch.cat([c[:, 0, :3], c[:, :, 3]], 1))
class Mlp6K(nn.Module):
    """rate-conditioned PackTF (n_cond=20): the 16 standard cond channels + ln k (chem, nucl, coag, cond) from PROC_SCALE_*"""
    def __init__(s, net):
        super().__init__(); s.net = net
        import math; s.register_buffer('lnk', torch.tensor([math.log(float(os.environ.get('PROC_SCALE_' + p, '1.0'))) for p in ('CHEM', 'NUCL', 'COAG', 'COND')], dtype=torch.float32))
    def forward(s, x, c): return s.net(x, torch.cat([c[:, 0, :3], c[:, :, 3], s.lnk.to(c.dtype)[None].expand(c.shape[0], 4)], 1))
class DNet(nn.Module):
    """rate-response net (AIDE-Microphysics research/rate_conditioned/rkmodels.py; superseded by the hybrid below, kept for the combo checkpoints): D(s, c20) = sum_p ln k_p * G_p(s, c16, ln k); exactly 0 at k = 1"""
    def __init__(s, d=256, nl=4, pack=4, heads=4, ff_mult=2):
        super().__init__(); import simple_models as SM; s.pack = pack; s.nt = 40 // pack
        s.tin = nn.Linear(2 * pack + 22, d); s.gin = nn.Linear(24, d); s.pos = nn.Parameter(torch.zeros(s.nt + 1, d))
        s.blocks = nn.ModuleList([SM.Blk(d, heads, ff_mult * d) for _ in range(nl)]); s.norm = nn.LayerNorm(d); s.hb = nn.Linear(d, 8 * pack); s.hg = nn.Linear(d, 8)
    def forward(s, x, c20):
        B = x.shape[0]; p = s.pack; nk, mk, gas = x[:, :40], x[:, 40:80], x[:, 80:]
        bt = torch.stack([nk.view(B, s.nt, p), mk.view(B, s.nt, p)], -1).reshape(B, s.nt, 2 * p)
        tok = torch.cat([bt, torch.cat([gas, c20], -1)[:, None].expand(B, s.nt, -1)], -1)
        t = torch.cat([s.tin(tok), s.gin(torch.cat([gas, c20, gas], -1))[:, None]], 1) + s.pos
        for b in s.blocks: t = b(t)
        t = s.norm(t); db = s.hb(t[:, :s.nt]).view(B, s.nt, p, 2, 4); dg = s.hg(t[:, s.nt]).view(B, 2, 4)
        G = torch.cat([db[:, :, :, 0].reshape(B, 40, 4), db[:, :, :, 1].reshape(B, 40, 4), dg], 1)
        return (G.float() * c20[:, None, 16:20].float()).sum(-1)
class Mlp6D(nn.Module):
    """EMU_RATE_NET: unmodified 16-cond student + rate-response net; only built when some PROC_SCALE_* != 1"""
    def __init__(s, net, dnet, lnk, canon=None):
        super().__init__(); s.net = net; s.dnet = dnet; s.register_buffer('lnk', lnk); s.has_canon = canon is not None
        if canon is not None:
            for n_, t_ in zip(('thrN', 'flN', 'flM'), canon): s.register_buffer(n_, t_.float())
    def forward(s, x, c):
        c16 = torch.cat([c[:, 0, :3], c[:, :, 3]], 1); b = s.net(x, c16).float()
        if s.has_canon:      # empty bins of the student's answer at the exact floors before the log-space response is added (rkmodels.canon_buffers in AIDE-Microphysics research/rate_conditioned)
            e = b[:, :40] < s.thrN; b = torch.cat([torch.where(e, s.flN.expand_as(e), b[:, :40]), torch.where(e, s.flM.expand_as(e), b[:, 40:80]), b[:, 80:]], 1)
        return b + s.dnet(x, torch.cat([c16, s.lnk.to(c16.dtype)[None].expand(c16.shape[0], 4)], 1))
class Mlp6H(nn.Module):
    """EMU_RATE_NET=hybrid:<rate-conditioned PackTF ckpt> (AIDE-Microphysics research/rate_conditioned/rkmodels.Hybrid): y = F(k) + (1 - w) * mask * (student - F(1)); w = smoothstep of
    max|ln k| from ln 1.5 to ln 4; mask = bins occupied (> 1e-5) in both k=1 answers. Only built when some PROC_SCALE_* != 1."""
    def __init__(s, net, fnet, lnk, thrN):
        super().__init__(); import math; s.net = net; s.fnet = fnet; s.register_buffer('lnk', lnk); s.register_buffer('thrN', thrN.float())
        t = min(max((float(lnk.abs().max()) - math.log(1.5)) / (math.log(4.0) - math.log(1.5)), 0.0), 1.0); s.w = t * t * (3 - 2 * t)
    def forward(s, x, c):
        c16 = torch.cat([c[:, 0, :3], c[:, :, 3]], 1); fk = s.fnet(x, torch.cat([c16, s.lnk.to(c16.dtype)[None].expand(c16.shape[0], 4)], 1)).float()
        if s.w >= 1.0: return fk
        f1 = s.fnet(x, torch.cat([c16, torch.zeros_like(c16[:, :4])], 1)).float(); b = s.net(x, c16).float()
        occ = ((b[:, :40] > s.thrN) & (f1[:, :40] > s.thrN)).float(); mask = torch.cat([occ, occ, torch.ones_like(b[:, 80:])], 1)
        return fk + (1.0 - s.w) * mask * (b - f1)
class Last(nn.Module):
    def __init__(s, net): super().__init__(); s.net = net
    def forward(s, x, c): return s.net(x, c)[:, -1]

def _wrap(core, dtype, mode):
    core = core.to(dev).eval(); fwd = torch.compile(core, mode=mode) if mode else core
    @torch.no_grad()
    def step6h(s, c):
        with torch.autocast('cuda', dtype=dtype, enabled=(dtype != torch.float32)): out = fwd(s, c)
        return torch.nan_to_num(out.float(), nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50, 50)
    return step6h

def load_sdpa(ckpt, d, nl, dtype=torch.float16, mode='reduce-overhead'):
    m = BinTF(d, nl).to(dev).eval(); m.load_state_dict(torch.load(ckpt, map_location=dev)['model']); return _wrap(SdpaBinTF(m), dtype, mode)

def load_student(path, dtype=torch.float16, mode=os.environ.get('EMU_COMPILE_MODE', 'reduce-overhead')):
    ck = torch.load(path, map_location=dev); a = ck['args']; arch = a['arch']
    if arch == 'convar': net = ConvMLPStep(hidden=a['hidden'], depth=a['depth']); net.load_state_dict(ck['model']); core = ConvAR(net, a.get('steps', 12))
    elif arch == 'mlp6': net = ConvMLPStep(hidden=a['hidden'], depth=a['depth'], n_cond=16); net.load_state_dict(ck['model']); core = Mlp6(net)
    elif arch == 'bintf':
        net = BinTF(a['d'], a['nl']); net.load_state_dict(ck['model']); core = SdpaBinTF(net) if a['nl'] > 0 and False else Last(net)
    elif arch == 'packtf':
        import simple_models as SM
        nc = ck['model']['tin.weight'].shape[1] - 2 * a['pack'] - 2
        net = SM.PackTF(a['d'], a['nl'], a['pack'], a.get('heads', 4), a.get('ffm', 2), n_cond=nc); net.load_state_dict(ck['model']); core = Mlp6K(net) if nc == 20 else Mlp6(net)
        rn = os.environ.get('EMU_RATE_NET', '')
        if rn and nc == 16:
            import math; lnk = torch.tensor([math.log(float(os.environ.get('PROC_SCALE_' + p, '1.0'))) for p in ('CHEM', 'NUCL', 'COAG', 'COND')], dtype=torch.float32)
            if bool((lnk != 0).any()) and rn.startswith('hybrid:'):
                fk_ = torch.load(rn[7:], map_location=dev); fk_ = fk_.get('model', fk_); fn = SM.PackTF(a['d'], a['nl'], a['pack'], a.get('heads', 4), a.get('ffm', 2), n_cond=20); fn.load_state_dict(fk_)
                import math; from dataset_v8 import NormStatsV8
                nm = NormStatsV8.load(os.environ.get('EMU_NORM', '/data/tomas-jax-output/emulator_v1/foundation_mlp180/norm_stats.npz'))
                z_ = nm.norm_state(torch.zeros(1, 82)); o_ = nm.norm_state(torch.ones(1, 82)); thr = ((o_ - z_)[0, :40] * math.log(1e-5) + z_[0, :40])
                core = Mlp6H(net, fn, lnk, thr); print('student_lib: hybrid rate net', rn[7:], 'ln k', lnk.tolist(), 'w', core.w, flush=True)
            elif bool((lnk != 0).any()):
                rk = torch.load(rn, map_location=dev); ra = rk.get('args', {}); dn = DNet(ra.get('d', 256), ra.get('nl', 4)); dn.load_state_dict(rk['dnet']); core = Mlp6D(net, dn, lnk, rk.get('canon'))
                print('student_lib: rate-response net', rn, 'ln k', lnk.tolist(), flush=True)
    return _wrap(core, dtype, mode)
