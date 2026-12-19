"""Show matched API timings by observed TP/SP change. No unmeasured paths are imputed."""
import argparse
from collections import defaultdict
import csv
from html import escape
import math
from pathlib import Path
from statistics import mean


def route(r, v):
    tp = int(r[v+'_chunks']) > 1
    sp = r[v+'_sp_transport'] == 'ce'
    return ('TP + SP' if sp else 'TP') if tp else ('SP' if sp else 'Fallback')


def cohorts(data):
    if any(r['exact'] != 'True' or r['warmup'] not in ('True','False') for r in data):
        raise ValueError('incomplete output comparison')
    hot = [r for r in data if r['warmup']=='False']
    if len(hot)!=33 or len({r['name'] for r in hot})!=33:
        raise ValueError('expected all 33 matched requests')
    for group, label, n in [('new','Unseen prompts',20), ('returning','Previously observed prompts',13)]:
        rows = [r for r in hot if (r['case']=='returning') == (group=='returning')]
        if len(rows)!=n:
            raise ValueError('cohort size mismatch')
        by_path = defaultdict(list)
        for r in rows:
            by_path[route(r,'e13'),route(r,'e15')].append(r)
        yield label, rows, sorted(by_path.items(), key=lambda item:(-len(item[1]),item[0]))


def render(data):
    variants = ('native','e13','e15')
    colors = ('#d3def0','#ffbf75','#52e4c2')
    white, muted, rule = '#f3f7ff', '#adbed6', '#344962'
    groups = list(cohorts(data))
    def times(rows):
        return [mean(float(r[v+'_api_s']) for r in rows) for v in variants]
    values = [t for _,_,paths in groups for _,rows in paths for t in times(rows)]
    if not all(math.isfinite(t) and t>0 for t in values):
        raise ValueError('invalid latency')
    lo, hi = math.floor(min(values)-.1), math.ceil(max(values)+.1)
    def x(t):
        return round(375 + (t-lo)*345/(hi-lo),2)
    elements = []
    def label(x,y,text,color=muted,size=15,anchor='start',bold=False):
        elements.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                        f'font-weight="{600 if bold else 400}">{escape(text)}</text>')
    def rect(x,y,w,h,color):
        elements.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
    label(28,40,'H3   /   API latency by execution path',white,25,bold=True)
    label(1126,39,'BF16    ·    TP2 × SP2    ·    124 frames',muted,16,'end')
    label(28,72,'Times are means in seconds. Positive savings favor E15. Warmups excluded.',size=16)
    y = 88
    for caption, rows, paths in groups:
        a,b,c = times(rows)
        rect(18,y,1118,47,'#1c304a')
        label(30,y+30,f'{caption}   /   {len(rows)}',white,18,bold=True)
        label(1124,y+30,f'Stock   {a:.2f} s       E13   {b:.2f} s       E15   {c:.2f} s       {100*(1-c/a):+.2f}% vs stock',
              white,17,'end',True)
        y += 77
        label(30,y,'E13 path')
        label(171,y,'E15 path')
        label(329,y,'N',anchor='end')
        for t in range(lo,hi+1,max(1,math.ceil((hi-lo)/7))):
            label(x(t),y,f'{t} s',anchor='middle')
            rect(x(t),y+9,1,50*len(paths),rule)
        for i,title in enumerate(('Stock','E13','E15')):
            label(822+82*i,y,title,colors[i],15,'end',True)
        label(1124,y,'vs E13',anchor='end')
        for (old,new),batch in paths:
            y += 50
            label(30,y-10,old,white)
            label(143,y-10,'→')
            label(171,y-10,new,white)
            label(329,y-10,str(len(batch)),white,anchor='end')
            vals = times(batch)
            for i,t in enumerate(vals):
                elements.append(f'<circle cx="{x(t)}" cy="{y-25+i*10}" r="4.5" fill="{colors[i]}"/>')
                label(822+82*i,y-10,f'{t:.2f}',colors[i],16,'end')
            diff = vals[1]-vals[2]
            label(1124,y-10,f'{diff:+.2f} s',colors[2] if diff>=0 else '#ff9696',16,'end',True)
            rect(25,y+9,1103,1,rule)
        y += 26
    label(30,y+13,'Each row compares the same requests across three runs. Fallback uses stock TP and SP within the research service.')
    h = y+36
    return '\n'.join([f'<svg xmlns="http://www.w3.org/2000/svg" width="1154" height="{h}" viewBox="0 0 1154 {h}" '
                      'role="img" aria-labelledby="title desc">',
                      '<title id="title">H3 E15 matched latency by route</title>',
                      '<desc id="desc">Unseen and returning prompts grouped by actual scheduling decisions. '
                      'The last column gives E13 time minus E15 time in seconds.</desc>',
                      f'<rect width="1154" height="{h}" rx="14" fill="#101c30"/>',
                      '<g font-family="Inter, DejaVu Sans, Arial, sans-serif" style="font-variant-numeric:tabular-nums">',
                      *elements,'</g>','</svg>'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path)
    args = parser.parse_args()
    with args.pairs.open(newline='',encoding='utf-8') as stream:
        print(render(list(csv.DictReader(stream))))
