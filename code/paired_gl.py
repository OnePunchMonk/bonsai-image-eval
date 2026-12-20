# SUPERSEDED by run_analysis.py family 'vendor_path'. WARNING: this script compares the Gemlite runs (Prism 4-bit text encoder) with bin_r512 (FP16 encoder); the encoder-matched baseline is bin_prism_r512.
import sys; sys.argv=['x']
exec(open('paired.py').read().split("res = {}")[0])
P={t:pp(load(t)) for t in ["ref_r512","bin_r512","gl_gemlite_r512","gl_unpacked_r512"]}
out={}
for name,a,b in [("gemlite_minus_unpackedLoop","gl_gemlite_r512","gl_unpacked_r512"),("gemlite_minus_ourPipeline1bit","gl_gemlite_r512","bin_r512"),("unpackedLoop_minus_ourPipeline1bit","gl_unpacked_r512","bin_r512"),("ref_minus_gemlite","ref_r512","gl_gemlite_r512")]:
    m,lo,hi=overall_boot([P[a],P[b]],[1,-1]); out[name]=dict(pt=pt([P[a],P[b]],[1,-1]),lo=lo,hi=hi); print(name,"%.3f [%.3f, %.3f]"%(out[name]['pt'],lo,hi))
import json; json.dump(out,open("res/paired_gl.json","w"),indent=1)
